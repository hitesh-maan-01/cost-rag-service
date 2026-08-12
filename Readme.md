# Cost-Efficient RAG Service

A document-based Question Answering (QA) service using Retrieval-Augmented
Generation (RAG), ChromaDB for vector storage, Gemini for embeddings and
generation, and FastAPI for the HTTP API.

The system supports PDF, HTML, and Markdown documents and includes:

- Document ingestion
- Token-based chunking
- Gemini embeddings
- ChromaDB vector storage
- Metadata filtering
- Top-K semantic retrieval
- Similarity-based no-context gate
- Grounded answer generation
- Source citations
- Query logging
- Idempotent re-ingestion
- Retrieval evaluation
- Answer evaluation
- Cost analysis


## Architecture

```text
                    INGESTION

        PDF / HTML / Markdown Documents
                     │
                     ▼
              Parse & Clean Text
                     │
                     ▼
          Token-Based Chunking
          Size = 800 tokens
          Overlap = 120 tokens
                     │
                     ▼
          Deterministic Chunk ID
                 SHA-256
                     │
                     ▼
          Gemini Embedding Model
          gemini-embedding-001
                     │
                     ▼
               ChromaDB
          Persistent Vector Store
                     │
                     ▼
              Stored Chunks
        + metadata + embeddings


                    QUERY

             User Question
                   │
                   ▼
          Gemini Query Embedding
                   │
                   ▼
              ChromaDB
             Top-K Search
                   │
                   ▼
          Similarity Threshold
                Gate
              /       \
            NO         YES
            │           │
            ▼           ▼
     "I don't have     Build grounded
      enough context"  prompt from chunks
            │           │
            │           ▼
            │      Gemini LLM
            │           │
            │           ▼
            └──────► Answer + Citations
                         │
                         ▼
                   JSON Response




## Retrieval Evaluation

The retrieval pipeline was evaluated on 20 fixed questions using Top-K = 5.

| Metric | Result |
|---|---:|
| Recall@5 | 1.000 |
| MRR | 0.975 |
| nDCG@5 | 0.970 |
| Context Precision | 0.560 |
| Evaluation Questions | 20 |

The results show strong retrieval performance. Recall@5 of 1.000
indicates that every evaluation question retrieved at least one
gold/reference chunk within the top five results. The MRR of 0.975
and nDCG@5 of 0.970 indicate that relevant evidence was generally
ranked near the top.

Context precision was 0.560, indicating that the main opportunity
for improvement is reducing less-relevant chunks in the top-K
retrieval results. Possible improvements include better chunking,
metadata filtering, reranking, and tuning the retrieval strategy.