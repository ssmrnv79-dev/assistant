"""
Оценка качества RAG системы через RAGAS 0.4.4 (collections API).
Использует AsyncOpenAI для метрик RAGAS.
"""

import os
import sys
import math
import asyncio
from pathlib import Path
from dotenv import load_dotenv

# Загрузка переменных окружения
env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

from datasets import Dataset

# ── RAGAS 0.4.x: современный API коллекций ──────────────────────────
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    AnswerRelevancy,
)

from rag_pipeline import RAGPipeline


EVALUATION_QUESTIONS = [
    "Что такое машинное обучение?",
    "Какие основные типы машинного обучения существуют?",
    "Что такое нейронная сеть?",
    "Как работают трансформеры в NLP?",
    "Что такое RAG и как он работает?"
]


def prepare_dataset(pipeline: RAGPipeline, questions: list) -> Dataset:
    """Подготовка датасета для RAGAS из вопросов."""
    questions_list = []
    answers_list = []
    contexts_list = []
    ground_truths_list = []

    print("[*] Получение ответов от RAG системы...\n")

    for i, question in enumerate(questions, 1):
        print(f"  {i}/{len(questions)}: {question}")

        result = pipeline.query(question, use_cache=False)

        questions_list.append(question)
        answers_list.append(result["answer"])

        context_texts = [doc["text"] for doc in result["context_docs"]]
        contexts_list.append(context_texts)

        ground_truths_list.append(result["answer"][:100])

        print("     [+] Ответ получен от OpenAI API")

    print()

    dataset_dict = {
        "question": questions_list,
        "answer": answers_list,
        "contexts": contexts_list,
        "ground_truth": ground_truths_list,
    }

    return Dataset.from_dict(dataset_dict)


async def evaluate_with_collections(dataset: Dataset):
    """
    Оценка через collections API (RAGAS 0.4.x).
    Использует ascore() для каждой метрики и агрегирует результаты вручную.
    """
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    evaluator_llm = llm_factory(
        model="gpt-4o-mini",
        client=client,
    )

    evaluator_embeddings = OpenAIEmbeddings(
        client=client,
        model="text-embedding-3-small",
    )

    faithfulness_metric = Faithfulness(llm=evaluator_llm)
    context_precision_metric = ContextPrecision(llm=evaluator_llm)
    answer_relevancy_metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    results = []

    print("[*] Запуск оценки метрик RAGAS (collections API)...")
    print("   (это займёт 1–2 минуты)\n")

    for i, row in enumerate(dataset, 1):
        question = row["question"]
        answer = row["answer"]
        contexts = row["contexts"]
        ground_truth = row["ground_truth"]

        print(f"  Оценка {i}/{len(dataset)}: {question}")

        # Faithfulness
        f_res = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )

        # Context Precision (требует reference, БЕЗ response)
        cp_res = await context_precision_metric.ascore(
            user_input=question,
            reference=ground_truth,
            retrieved_contexts=contexts,
        )

        # Answer Relevancy
        ar_res = await answer_relevancy_metric.ascore(
            user_input=question,
            response=answer,
        )

        results.append({
            "question": question,
            "faithfulness": f_res.value,
            "context_precision": cp_res.value,
            "answer_relevancy": ar_res.value,
        })

        print(
            f"     Faithfulness={f_res.value:.4f}, "
            f"ContextPrecision={cp_res.value:.4f}, "
            f"AnswerRelevancy={ar_res.value:.4f}"
        )

    return results


def safe_avg(values):
    """Среднее с игнорированием NaN."""
    valid = [
        v for v in values
        if not (isinstance(v, float) and math.isnan(v))
    ]
    return sum(valid) / len(valid) if valid else 0.0


def evaluate_rag_system():
    """Основная функция оценки RAG-системы."""
    print("=" * 70)
    print("ОЦЕНКА КАЧЕСТВА RAG-СИСТЕМЫ (API MODE) ЧЕРЕЗ RAGAS 0.4.4")
    print("=" * 70)
    print()

    if not os.getenv("OPENAI_API_KEY"):
        print("[ОШИБКА] OPENAI_API_KEY не установлен")
        sys.exit(1)

    try:
        print("[*] Инициализация RAG системы (API mode)...\n")
        pipeline = RAGPipeline(
            collection_name="api_rag_collection",
            cache_db_path="api_rag_cache.db",
            data_file="data/docs.txt",
            model="gpt-4o-mini",
        )
        print("\n[OK] RAG система готова к оценке\n")
    except Exception as e:
        print(f"[ОШИБКА] Ошибка инициализации RAG pipeline: {e}")
        sys.exit(1)

    print("=" * 70)
    dataset = prepare_dataset(pipeline, EVALUATION_QUESTIONS)
    print("=" * 70)

    try:
        results = asyncio.run(evaluate_with_collections(dataset))
    except Exception as e:
        print(f"[ОШИБКА] Ошибка при оценке: {e}")
        sys.exit(1)

    # Агрегация
    avg_faithfulness = safe_avg([r["faithfulness"] for r in results])
    avg_context_precision = safe_avg([r["context_precision"] for r in results])
    avg_answer_relevancy = safe_avg([r["answer_relevancy"] for r in results])

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 70)
    print()
    print("[МЕТРИКИ] Средние значения:")
    print(f"   Faithfulness (точность ответа):          {avg_faithfulness:.4f}")
    print(f"   Context Precision (точность контекста):  {avg_context_precision:.4f}")
    print(f"   Answer Relevancy (релевантность):        {avg_answer_relevancy:.4f}")

    avg_score = (
        avg_faithfulness
        + avg_context_precision
        + avg_answer_relevancy
    ) / 3

    print(f"\n{'─'*70}")
    print(f"[ИТОГО] Средний балл: {avg_score:.4f}")

    if avg_score >= 0.7:
        print("   Оценка: Отличное качество! [OK]")
    elif avg_score >= 0.5:
        print("   Оценка: Удовлетворительное качество [!]")
    else:
        print("   Оценка: Требует значительного улучшения [X]")

    print("\n" + "=" * 70)
    print("ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ ПО ВОПРОСАМ")
    print("=" * 70)

    for i, r in enumerate(results, 1):
        print(f"\n{i}. {r['question']}")
        print(f"   Faithfulness:       {r['faithfulness']:.4f}")
        print(f"   Context Precision:  {r['context_precision']:.4f}")
        print(f"   Answer Relevancy:   {r['answer_relevancy']:.4f}")

    print("\n" + "=" * 70)
    print("[OK] Оценка завершена!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    evaluate_rag_system()
