"""Run ingest twice on same corpus, verify vector count is unchanged."""
from app.vector_store import count_vectors
from scripts.ingest import ingest_path
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "./corpus"

print("=== First ingest ===")
ingest_path(path, 800, 120)
count_1 = count_vectors()

print("\n=== Second ingest (same corpus) ===")
ingest_path(path, 800, 120)
count_2 = count_vectors()

print(f"\nBefore: {count_1} vectors | After re-ingest: {count_2} vectors")
assert count_1 == count_2, "FAILED: duplicate vectors created!"
print("PASSED: idempotent re-ingest confirmed, no duplicates.")