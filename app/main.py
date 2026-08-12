from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

from app.rag_pipeline import answer_query
from app.vector_store import ensure_collection, count_vectors

app = FastAPI(title="Cost-Efficient RAG Service")


class QueryRequest(BaseModel):
    question: str
    k: Optional[int] = None
    filter: Optional[dict] = None


@app.on_event("startup")
def startup():
    ensure_collection()


@app.post("/query")
def query(req: QueryRequest):
    return answer_query(req.question, k=req.k, metadata_filter=req.filter)


@app.get("/health")
def health():
    return {"status": "ok", "vector_count": count_vectors()}