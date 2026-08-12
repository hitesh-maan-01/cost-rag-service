import json
import os
import time
from collections import Counter

from google import genai
from google.genai import types

from app.rag_pipeline import answer_query
from app.config import settings
import re

# ================================================================
# PATHS
# ================================================================

QUESTIONS_FILE = "eval/questions.json"

RESULTS_DIR = "eval/results"

METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "answer_metrics.json"
)

DETAILS_FILE = os.path.join(
    RESULTS_DIR,
    "answer_eval_details.json"
)


# ================================================================
# CREATE RESULT DIRECTORY
# ================================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ================================================================
# JUDGE CLIENT
# ================================================================

judge_client = genai.Client(
    api_key=settings.JUDGE_API_KEY
)


# ================================================================
# JUDGE PROMPT
# ================================================================

JUDGE_PROMPT = """
You are evaluating the answer produced by a Retrieval-Augmented
Generation (RAG) system.

Evaluate ONLY using the retrieved context.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}


Evaluate two things from 1 to 5.


1. Faithfulness

5 = Every factual claim is directly supported by the retrieved context.

4 = Almost completely supported; only very minor wording differences.

3 = Mostly supported, but some claims are unclear or weakly supported.

2 = Several unsupported claims.

1 = Mostly hallucinated or contradicted by the context.


2. Relevance

5 = Directly and completely answers the question.

4 = Answers the question with minor unnecessary information.

3 = Partially answers the question.

2 = Mostly off-topic or incomplete.

1 = Does not answer the question.


If the system correctly says it does not have enough context,
that is appropriate when the retrieved context does not contain
the answer.


Respond ONLY with valid JSON:

{{
    "faithfulness": <integer 1-5>,
    "relevance": <integer 1-5>,
    "reasoning": "<short explanation>"
}}
"""


# ================================================================
# QUOTA DETECTION
# ================================================================
def extract_retry_delay(error: Exception, default: int = 20) -> int:
    match = re.search(r"retry in (\d+\.?\d*)s", str(error))
    if match:
        return int(float(match.group(1))) + 2
    return default

def is_quota_error(error: Exception) -> bool:

    text = str(error).upper()

    return (
        "429" in text
        or "RESOURCE_EXHAUSTED" in text
        or "QUOTA" in text
        or "RATE LIMIT" in text
    )


# ================================================================
# LLM JUDGE
# ================================================================

def llm_judge(
    question: str,
    context: str,
    answer: str
) -> dict:

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context,
        answer=answer
    )

    attempts = max(
        1,
        settings.MAX_JUDGE_RETRIES
    )

    for attempt in range(attempts):

        try:

            response = judge_client.models.generate_content(

                model=settings.JUDGE_MODEL,

                contents=prompt,

                config=types.GenerateContentConfig(

                    temperature=0,

                    response_mime_type="application/json"
                )
            )

            text = (
                response.text or ""
            ).strip()

            if not text:

                return {
                    "faithfulness": 0,
                    "relevance": 0,
                    "reasoning": "JUDGE_EMPTY_RESPONSE",
                    "status": "judge_failed"
                }

            result = json.loads(text)

            faithfulness = int(
                result.get(
                    "faithfulness",
                    0
                )
            )

            relevance = int(
                result.get(
                    "relevance",
                    0
                )
            )

            reasoning = str(
                result.get(
                    "reasoning",
                    ""
                )
            )

            return {

                "faithfulness": faithfulness,

                "relevance": relevance,

                "reasoning": reasoning,

                "status": "success"
            }

        except json.JSONDecodeError:

            return {

                "faithfulness": 0,

                "relevance": 0,

                "reasoning": "JUDGE_PARSE_FAILED",

                "status": "judge_failed"
            }

        except Exception as e:

            print(
                f"Judge failed "
                f"(attempt {attempt + 1}/{attempts}): "
                f"{e}"
            )

            # ----------------------------------------------------
            # Do NOT repeatedly retry daily quota errors.
            # ----------------------------------------------------

            if is_quota_error(e):
                if attempt < attempts - 1:
                    delay = extract_retry_delay(e)
                    print(f"Judge quota hit — waiting {delay}s before retry...")
                    time.sleep(delay)
                    continue
                return {
                    "faithfulness": 0,
                    "relevance": 0,
                    "reasoning": "JUDGE_QUOTA_ERROR: " + str(e),
                    "status": "judge_quota_failed"
                }

            if attempt < attempts - 1:

                time.sleep(2)

                continue

            return {

                "faithfulness": 0,

                "relevance": 0,

                "reasoning": (
                    "JUDGE_FAILED: "
                    + str(e)
                ),

                "status": "judge_failed"
            }

    return {

        "faithfulness": 0,

        "relevance": 0,

        "reasoning": "JUDGE_FAILED",

        "status": "judge_failed"
    }


# ================================================================
# NORMALIZATION
# ================================================================

def normalize(text: str) -> str:

    return (
        text
        .lower()
        .strip()
        .replace(".", "")
        .replace(",", "")
        .replace("!", "")
        .replace("?", "")
        .replace(":", "")
        .replace(";", "")
        .split()
    )


# ================================================================
# EXACT MATCH
# ================================================================

def exact_match(
    pred: str,
    gold: str
) -> int:

    return int(
        normalize(pred)
        == normalize(gold)
    )


# ================================================================
# F1
# ================================================================

def f1_score(
    pred: str,
    gold: str
) -> float:

    pred_tokens = normalize(pred)

    gold_tokens = normalize(gold)

    if not pred_tokens or not gold_tokens:

        return 0.0

    pred_counter = Counter(
        pred_tokens
    )

    gold_counter = Counter(
        gold_tokens
    )

    common = sum(
        (
            pred_counter
            & gold_counter
        ).values()
    )

    if common == 0:

        return 0.0

    precision = (
        common
        / len(pred_tokens)
    )

    recall = (
        common
        / len(gold_tokens)
    )

    if precision + recall == 0:

        return 0.0

    return (
        2
        * precision
        * recall
        / (precision + recall)
    )


# ================================================================
# BUILD CONTEXT
# ================================================================

def build_context(
    retrieved_chunks: list
) -> str:

    if not retrieved_chunks:

        return "NO RETRIEVED CONTEXT"

    context_parts = []

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        payload = chunk.get(
            "payload",
            {}
        )

        text = payload.get(
            "text",
            ""
        )

        score = chunk.get(
            "score",
            0
        )

        source = payload.get(
            "source",
            "unknown"
        )

        page = payload.get(
            "page",
            "N/A"
        )

        context_parts.append(

            f"""
--- Chunk {i} ---
Similarity: {score:.4f}
Source: {source}
Page: {page}

{text}
"""
        )

    return "\n".join(
        context_parts
    )


# ================================================================
# RUN EVALUATION
# ================================================================

def run_eval():

    # ------------------------------------------------------------
    # Load questions
    # ------------------------------------------------------------

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        questions = json.load(f)

    questions = questions[
        :settings.EVAL_QUESTIONS
    ]

    print("=" * 70)
    print("RAG ANSWER EVALUATION")
    print("=" * 70)

    print(
        f"Questions: {len(questions)}"
    )

    print(
        f"Generation model: "
        f"{settings.GENERATION_MODEL}"
    )

    print(
        f"Judge model: "
        f"{settings.JUDGE_MODEL}"
    )

    print(
        "Judge key: "
        + (
            "SEPARATE"
            if settings.JUDGE_API_KEY
            != settings.GEMINI_API_KEY
            else "SAME AS GENERATION"
        )
    )

    print()

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    faithfulness_scores = []

    relevance_scores = []

    em_scores = []

    f1_scores = []

    successful_questions = 0

    generation_failures = 0

    judge_failures = 0

    quota_failures = 0

    errors = 0

    details = []

    # ------------------------------------------------------------
    # Process questions
    # ------------------------------------------------------------

    for index, q in enumerate(
        questions,
        start=1
    ):

        question = q.get(
            "question",
            ""
        )

        print(
            f"[{index}/{len(questions)}] "
            f"{question}"
        )

        # ========================================================
        # RAG
        # ========================================================

        try:

            result = answer_query(
                question
            )

        except Exception as e:

            errors += 1

            print(
                f"ERROR during RAG: {e}"
            )

            details.append({

                "question": question,

                "status": "error",

                "error": str(e)
            })

            print()

            continue

        # ========================================================
        # RETRIEVED CONTEXT
        # ========================================================

        retrieved_chunks = result.get(
            "retrieved_chunks",
            result.get(
                "chunks",
                []
            )
        )

        context = build_context(
            retrieved_chunks
        )

        answer = result.get(
            "answer",
            ""
        )

        rag_status = result.get(
            "status",
            "unknown"
        )

        # ========================================================
        # GENERATION FAILURE
        # ========================================================

        if rag_status == "generation_failed":

            generation_failures += 1

            error_text = result.get(
                "error",
                "UNKNOWN_GENERATION_ERROR"
            )

            if (
                "QUOTA" in error_text.upper()
                or "429" in error_text
                or "RESOURCE_EXHAUSTED"
                in error_text.upper()
            ):

                quota_failures += 1

            print(
                "Status: generation_failed"
            )

            print(
                f"Reason: {error_text}"
            )

            details.append({

                "question": question,

                "status": "generation_failed",

                "generation_error": error_text,

                "retrieved_chunks": retrieved_chunks,

                "latency_ms": result.get(
                    "latency_ms",
                    0
                )
            })

            print()

            continue

        # ========================================================
        # SUCCESSFUL GENERATION
        # ========================================================

        successful_questions += 1

        # ========================================================
        # JUDGE
        # ========================================================

        judge = llm_judge(
            question,
            context,
            answer
        )

        faithfulness = int(
            judge.get(
                "faithfulness",
                0
            )
        )

        relevance = int(
            judge.get(
                "relevance",
                0
            )
        )

        judge_status = judge.get(
            "status",
            "unknown"
        )

        if judge_status != "success":

            judge_failures += 1

        else:

            faithfulness_scores.append(
                faithfulness
            )

            relevance_scores.append(
                relevance
            )

        # ========================================================
        # EXACT MATCH + F1
        # ========================================================

        em = None

        f1 = None

        if "gold_answer" in q:

            gold_answer = q[
                "gold_answer"
            ]

            em = exact_match(
                answer,
                gold_answer
            )

            f1 = f1_score(
                answer,
                gold_answer
            )

            em_scores.append(
                em
            )

            f1_scores.append(
                f1
            )

        # ========================================================
        # PRINT
        # ========================================================

        print(
            f"Faithfulness: "
            f"{faithfulness} | "
            f"Relevance: "
            f"{relevance}"
        )

        if em is not None:

            print(
                f"Exact Match: "
                f"{em} | "
                f"F1: "
                f"{f1:.4f}"
            )

        # ========================================================
        # SAVE DETAIL
        # ========================================================

        details.append({

            "question": question,

            "status": "success",

            "answer": answer,

            "retrieved_chunks": retrieved_chunks,

            "judge": judge,

            "exact_match": em,

            "f1": f1,

            "latency_ms": result.get(
                "latency_ms",
                0
            ),

            "chunks_retrieved": result.get(
                "chunks_retrieved",
                len(retrieved_chunks)
            )
        })

        print()

    # ============================================================
    # SAFE AVERAGE
    # ============================================================

    def average(values):

        if not values:

            return None

        return round(
            sum(values)
            / len(values),
            2
        )

    # ============================================================
    # FINAL METRICS
    # ============================================================

    metrics = {

        "faithfulness_avg": average(
            faithfulness_scores
        ),

        "relevance_avg": average(
            relevance_scores
        ),

        "em": average(
            em_scores
        ),

        "f1": average(
            f1_scores
        ),

        "num_questions": len(
            questions
        ),

        "successful_questions":
            successful_questions,

        "generation_failures":
            generation_failures,

        "judge_failures":
            judge_failures,

        "quota_failures":
            quota_failures,

        "errors":
            errors
    }

    # ============================================================
    # SAVE METRICS
    # ============================================================

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    # ============================================================
    # SAVE DETAILED RESULTS
    # ============================================================

    with open(
        DETAILS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            details,
            f,
            indent=2,
            ensure_ascii=False
        )

    # ============================================================
    # FINAL OUTPUT
    # ============================================================

    print()
    print("=" * 70)
    print("FINAL ANSWER METRICS")
    print("=" * 70)

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    print()
    print(
        f"Detailed results saved to: "
        f"{DETAILS_FILE}"
    )

    print(
        f"Metrics saved to: "
        f"{METRICS_FILE}"
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    run_eval()