import argparse
import os
from app.loaders import load_document
from app.chunking import chunk_text, make_point_id
from app.embeddings import embed_texts
from app.vector_store import ensure_collection, upsert_chunks, count_vectors


def ingest_path(path: str, chunk_size: int, overlap: int):
    ensure_collection()
    files = []
    for root, _, filenames in os.walk(path):
        for fn in filenames:
            if fn.lower().endswith((".pdf", ".html", ".htm", ".md")):
                files.append(os.path.join(root, fn))

    total_points = 0
    for filepath in files:
        docs = load_document(filepath)
        for doc in docs:
            chunks = chunk_text(doc["text"], chunk_size, overlap)
            vectors = embed_texts(chunks)

            points = []
            for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
                point_id = make_point_id(filepath, i, chunk)
                points.append({
                    "id": point_id,
                    "vector": vec,
                    "payload": {
                        "text": chunk,
                        "source": doc["source"],
                        "page": doc.get("page", 1),
                        "doc_type": doc.get("doc_type", "unknown"),
                    },
                })
            upsert_chunks(points)
            total_points += len(points)

    print(f"Ingested {len(files)} files, {total_points} chunks upserted.")
    print(f"Total vectors in collection now: {count_vectors()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Folder of PDF/HTML/MD files")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=120)
    args = parser.parse_args()
    ingest_path(args.path, args.chunk_size, args.overlap)