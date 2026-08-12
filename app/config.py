import os
from dotenv import load_dotenv

load_dotenv()


class Settings:

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()

    # Separate key/project recommended for the evaluation judge.
    # If not provided, it falls back to GEMINI_API_KEY.
    JUDGE_API_KEY: str = (
        os.getenv("JUDGE_API_KEY", "").strip()
        or GEMINI_API_KEY
    )

    # ============================================================
    # CHROMA
    # ============================================================

    CHROMA_PERSIST_DIR: str = os.getenv(
        "CHROMA_PERSIST_DIR",
        "./chroma_data"
    )

    CHROMA_COLLECTION: str = os.getenv(
        "CHROMA_COLLECTION",
        "rag_docs"
    )

    # ============================================================
    # CHUNKING
    # ============================================================

    CHUNK_SIZE: int = int(
        os.getenv("CHUNK_SIZE", "800")
    )

    CHUNK_OVERLAP: int = int(
        os.getenv("CHUNK_OVERLAP", "120")
    )

    # ============================================================
    # EMBEDDINGS
    # ============================================================

    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "models/text-embedding-004"
    )

    EMBEDDING_DIM: int = int(
        os.getenv("EMBEDDING_DIM", "768")
    )

    # ============================================================
    # GENERATION
    # ============================================================

    GENERATION_MODEL: str = os.getenv(
        "GENERATION_MODEL",
        "gemini-2.5-flash"
    )

    # ============================================================
    # EVALUATION JUDGE
    # ============================================================

    JUDGE_MODEL: str = os.getenv(
        "JUDGE_MODEL",
        "gemini-2.5-flash"
    )

    # ============================================================
    # RAG SETTINGS
    # ============================================================

    SIMILARITY_THRESHOLD: float = float(
        os.getenv("SIMILARITY_THRESHOLD", "0.72")
    )

    TOP_K_DEFAULT: int = int(
        os.getenv("TOP_K_DEFAULT", "3")
    )

    # ============================================================
    # EVALUATION
    # ============================================================

    EVAL_QUESTIONS: int = int(
        os.getenv("EVAL_QUESTIONS", "10")
    )

    # Don't repeatedly hit Gemini when quota is exhausted.
    MAX_JUDGE_RETRIES: int = int(
        os.getenv("MAX_JUDGE_RETRIES", "1")
    )

    MAX_GENERATION_RETRIES: int = int(
        os.getenv("MAX_GENERATION_RETRIES", "1")
    )


settings = Settings()


# ================================================================
# VALIDATION
# ================================================================

if not settings.GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. "
        "Add it to your .env file."
    )