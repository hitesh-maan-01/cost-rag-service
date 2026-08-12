import chromadb
from app.config import settings

_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)


def ensure_collection():
    """Chroma creates the collection lazily if it doesn't exist."""
    _client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _collection():
    return _client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(points: list[dict]):
    """
    points: [{id, vector, payload}]

    Chroma's upsert is natively idempotent by ID.
    """
    collection = _collection()

    collection.upsert(
        ids=[p["id"] for p in points],
        embeddings=[p["vector"] for p in points],
        documents=[p["payload"]["text"] for p in points],
        metadatas=[
            {k: v for k, v in p["payload"].items() if k != "text"}
            for p in points
        ],
    )


def search(
    query_vector: list[float],
    k: int,
    metadata_filter: dict | None = None,
):
    """
    Search Chroma and normalize the result into an object containing:

        result.id
        result.score
        result.payload

    Chroma returns cosine distance, so:
        similarity = 1 - distance
    """

    collection = _collection()

    where = metadata_filter if metadata_filter else None

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    class Result:
        def __init__(self, result_id, score, payload):
            self.id = result_id
            self.score = score
            self.payload = payload

    out = []

    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):

            result_id = results["ids"][0][i]

            distance = results["distances"][0][i]

            # Chroma cosine distance -> cosine similarity
            similarity = 1 - distance

            payload = {}

            if results["metadatas"] and results["metadatas"][0]:
                metadata = results["metadatas"][0][i]

                if metadata:
                    payload = dict(metadata)

            if results["documents"] and results["documents"][0]:
                payload["text"] = results["documents"][0][i]

            out.append(
                Result(
                    result_id=result_id,
                    score=similarity,
                    payload=payload,
                )
            )

    return out


def count_vectors() -> int:
    return _collection().count()