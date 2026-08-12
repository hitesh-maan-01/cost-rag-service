import logging
import json
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_service")


def log_query(question: str, chunk_count: int, tokens_used: int, latency_ms: int,
               hallucination_gate_triggered: bool = False):
    logger.info(json.dumps({
        "event": "query",
        "timestamp": time.time(),
        "question": question,
        "chunk_count": chunk_count,
        "tokens_used": tokens_used,
        "latency_ms": latency_ms,
        "no_context_gate_triggered": hallucination_gate_triggered,
    }))