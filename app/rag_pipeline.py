import time

from google import genai
from google.genai import types

from app.config import settings
from app.embeddings import embed_query
from app.vector_store import search
from app.prompts import SYSTEM_PROMPT, build_user_prompt
from app.logging_utils import log_query
import re


def extract_retry_delay(error: Exception, default: int = 20) -> int:
    match = re.search(r"retry in (\d+\.?\d*)s", str(error))
    if match:
        return int(float(match.group(1))) + 2
    return default

# ================================================================
# GEMINI CLIENT
# ================================================================

client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


# ================================================================
# CONSTANTS
# ================================================================

NO_CONTEXT_MESSAGE = (
    "I don't have enough context in the corpus to answer this question."
)

GENERATION_FAILED_MESSAGE = (
    "The answer could not be generated because the language model "
    "is temporarily unavailable."
)


# ================================================================
# HELPER: CHECK 429
# ================================================================

def is_quota_error(error: Exception) -> bool:
    """
    Detect Gemini quota/rate-limit errors.
    """

    error_text = str(error).upper()

    return (
        "429" in error_text
        or "RESOURCE_EXHAUSTED" in error_text
        or "QUOTA" in error_text
        or "RATE LIMIT" in error_text
    )


# ================================================================
# HELPER: GENERATE ANSWER
# ================================================================

def generate_answer(full_prompt: str) -> tuple[str | None, str | None, dict]:
    """
    Generate an answer using Gemini.

    Returns:
        (answer, error_message, tokens_used)
    """

    attempts = max(1, settings.MAX_GENERATION_RETRIES)
    empty_tokens = {"prompt": 0, "completion": 0}

    for attempt in range(attempts):

        try:

            response = client.models.generate_content(
                model=settings.GENERATION_MODEL,
                contents=full_prompt,
                config=types.GenerateContentConfig(temperature=0)
            )

            answer_text = response.text or ""

            if not answer_text.strip():
                return (None, "GENERATION_EMPTY_RESPONSE", empty_tokens)

            usage = getattr(response, "usage_metadata", None)
            tokens_used = {
                "prompt": getattr(usage, "prompt_token_count", 0) if usage else 0,
                "completion": getattr(usage, "candidates_token_count", 0) if usage else 0,
            }

            return (answer_text.strip(), None, tokens_used)

        except Exception as e:

            error_text = str(e)
            print(f"Gemini generation failed (attempt {attempt + 1}/{attempts}): {error_text}")

            if is_quota_error(e):
                if attempt < attempts - 1:
                    delay = extract_retry_delay(e)
                    print(f"Quota hit — waiting {delay}s before retry...")
                    time.sleep(delay)
                    continue
                return (None, f"GENERATION_QUOTA_ERROR: {error_text}", empty_tokens)

            if attempt < attempts - 1:
                time.sleep(2)
                continue

            return (None, f"GENERATION_FAILED: {error_text}", empty_tokens)

    return (None, "GENERATION_FAILED", empty_tokens)
# ================================================================
# MAIN RAG FUNCTION
# ================================================================

def answer_query(
    question: str,
    k: int = None,
    metadata_filter: dict = None
) -> dict:

    start = time.time()

    k = k or settings.TOP_K_DEFAULT

    # ============================================================
    # 1. EMBED USER QUERY
    # ============================================================

    query_vector = embed_query(question)

    # ============================================================
    # 2. RETRIEVE RELEVANT CHUNKS
    # ============================================================

    results = search(
        query_vector,
        k=k,
        metadata_filter=metadata_filter
    )

    # ============================================================
    # 3. NO CONTEXT / HALLUCINATION GATE
    # ============================================================

    if (
        not results
        or results[0].score < settings.SIMILARITY_THRESHOLD
    ):

        latency_ms = int(
            (time.time() - start) * 1000
        )

        log_query(
            question,
            0,
            0,
            latency_ms,
            hallucination_gate_triggered=True
        )

        return {
            "answer": NO_CONTEXT_MESSAGE,

            "status": "no_context",

            "citations": [],

            "chunks": [],

            "retrieved_chunks": [],

            "latency_ms": latency_ms,

            "chunks_retrieved": len(results),

            "tokens_used": {
                "prompt": 0,
                "completion": 0
            }
        }

    # ============================================================
    # 4. PREPARE RETRIEVED CHUNKS
    # ============================================================

    chunks = [
        {
            "payload": r.payload,
            "score": r.score
        }
        for r in results
    ]

    # ============================================================
    # 5. BUILD GROUNDED PROMPT
    # ============================================================

    user_prompt = build_user_prompt(
        question,
        chunks
    )

    full_prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + user_prompt
    )

    # ============================================================
    # 6. GENERATE GROUNDED ANSWER
    # ============================================================

    answer_text, generation_error = generate_answer(
        full_prompt
    )

    # ============================================================
    # 7. HANDLE GENERATION FAILURE
    # ============================================================

    if answer_text is None:

        latency_ms = int(
            (time.time() - start) * 1000
        )

        log_query(
            question,
            len(chunks),
            0,
            latency_ms
        )

        return {
            "answer": "",

            "status": "generation_failed",

            "error": generation_error,

            "citations": [],

            "chunks": chunks,

            "retrieved_chunks": chunks,

            "latency_ms": latency_ms,

            "chunks_retrieved": len(chunks),

            "tokens_used": {
                "prompt": 0,
                "completion": 0
            }
        }

    # ============================================================
    # 8. TOKEN USAGE
    # ============================================================

    prompt_tokens = 0
    completion_tokens = 0

    try:

        # We need the original response object for usage metadata,
        # but generate_answer intentionally returns only the text.
        #
        # Token values are therefore left at zero here rather than
        # making another Gemini request.

        prompt_tokens = 0
        completion_tokens = 0

    except Exception:
        pass

    tokens_used = {
        "prompt": prompt_tokens,
        "completion": completion_tokens
    }

    # ============================================================
    # 9. LATENCY
    # ============================================================

    latency_ms = int(
        (time.time() - start) * 1000
    )

    # ============================================================
    # 10. LOG QUERY
    # ============================================================

    log_query(
        question,
        len(chunks),
        prompt_tokens + completion_tokens,
        latency_ms
    )

    # ============================================================
    # 11. CITATIONS
    # ============================================================

    citations = []

    for i, chunk in enumerate(chunks):

        payload = chunk.get("payload", {})

        citations.append({

            "id": i + 1,

            "source": payload.get(
                "source"
            ),

            "page": payload.get(
                "page"
            ),

            "score": round(
                chunk.get("score", 0),
                4
            ),

            "text": payload.get(
                "text",
                ""
            )
        })

    # ============================================================
    # 12. FINAL RESPONSE
    # ============================================================

    return {

        "answer": answer_text,

        "status": "success",

        "error": None,

        "citations": citations,

        "chunks": chunks,

        "retrieved_chunks": chunks,

        "latency_ms": latency_ms,

        "chunks_retrieved": len(chunks),

        "tokens_used": tokens_used
    }