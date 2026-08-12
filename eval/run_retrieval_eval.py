import json
import os

import numpy as np

from app.embeddings import embed_query
from app.vector_store import search
from app.config import settings

K = settings.TOP_K_DEFAULT


def recall_at_k(retrieved_ids, gold_ids):
    """
    Hit/Recall@K.

    Returns 1 if at least one gold chunk was retrieved,
    otherwise 0.
    """
    return 1.0 if set(retrieved_ids) & set(gold_ids) else 0.0


def reciprocal_rank(retrieved_ids, gold_ids):
    """
    Reciprocal Rank / MRR component.

    Returns 1/rank of the first relevant retrieved chunk.
    """
    gold_ids = set(gold_ids)

    for rank, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in gold_ids:
            return 1.0 / rank

    return 0.0


def dcg_at_k(relevances):
    """
    Discounted Cumulative Gain.
    """
    return sum(
        rel / np.log2(idx + 2)
        for idx, rel in enumerate(relevances)
    )


def ndcg_at_k(retrieved_ids, gold_ids):
    """
    nDCG@K based on binary relevance.
    """

    gold_ids = set(gold_ids)

    relevances = [
        1 if retrieved_id in gold_ids else 0
        for retrieved_id in retrieved_ids
    ]

    ideal = sorted(relevances, reverse=True)

    dcg = dcg_at_k(relevances)
    idcg = dcg_at_k(ideal)

    if idcg == 0:
        return 0.0

    return dcg / idcg


def context_precision(retrieved_ids, gold_ids):
    """
    Fraction of retrieved chunks that are relevant.
    """

    if not retrieved_ids:
        return 0.0

    gold_ids = set(gold_ids)

    relevant = sum(
        1 for retrieved_id in retrieved_ids
        if retrieved_id in gold_ids
    )

    return relevant / len(retrieved_ids)


def run_eval():

    questions_path = os.path.join(
        "eval",
        "questions.json",
    )

    results_dir = os.path.join(
        "eval",
        "results",
    )

    os.makedirs(results_dir, exist_ok=True)

    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    recalls = []
    reciprocal_ranks = []
    ndcgs = []
    precisions = []

    print("=" * 60)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 60)
    print(f"Questions: {len(questions)}")
    print(f"Top-K: {K}")
    print()

    for index, question in enumerate(questions, start=1):

        question_text = question["question"]

        gold_ids = [
            str(chunk_id)
            for chunk_id in question["gold_chunk_ids"]
        ]

        print(
            f"[{index}/{len(questions)}] "
            f"{question_text}"
        )

        # Embed question
        query_vector = embed_query(question_text)

        # Retrieve top-K chunks
        results = search(
            query_vector,
            k=K,
        )

        # Extract deterministic Chroma IDs
        retrieved_ids = [
            str(result.id)
            for result in results
        ]

        # Calculate metrics
        recall = recall_at_k(
            retrieved_ids,
            gold_ids,
        )

        rr = reciprocal_rank(
            retrieved_ids,
            gold_ids,
        )

        ndcg = ndcg_at_k(
            retrieved_ids,
            gold_ids,
        )

        precision = context_precision(
            retrieved_ids,
            gold_ids,
        )

        recalls.append(recall)
        reciprocal_ranks.append(rr)
        ndcgs.append(ndcg)
        precisions.append(precision)

        print(
            f"  Retrieved: {len(retrieved_ids)} | "
            f"Recall@{K}: {recall:.3f} | "
            f"RR: {rr:.3f} | "
            f"nDCG@{K}: {ndcg:.3f} | "
            f"Precision: {precision:.3f}"
        )

        print()

    # Aggregate metrics
    metrics = {
        "k": K,
        "recall_at_k": round(
            float(np.mean(recalls)),
            3,
        ),
        "mrr": round(
            float(np.mean(reciprocal_ranks)),
            3,
        ),
        "ndcg_at_k": round(
            float(np.mean(ndcgs)),
            3,
        ),
        "context_precision": round(
            float(np.mean(precisions)),
            3,
        ),
        "num_questions": len(questions),
    }

    output_path = os.path.join(
        results_dir,
        "retrieval_metrics.json",
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=2,
        )

    print("=" * 60)
    print("FINAL RETRIEVAL METRICS")
    print("=" * 60)

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    print()
    print(
        f"Saved to: {output_path}"
    )


if __name__ == "__main__":
    run_eval()