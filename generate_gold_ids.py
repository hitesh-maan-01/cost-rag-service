import json
import os

import chromadb

from app.config import settings


# ---------------------------------------------------------
# Connect to your existing Chroma collection
# ---------------------------------------------------------

client = chromadb.PersistentClient(
    path=settings.CHROMA_PERSIST_DIR
)

collection = client.get_or_create_collection(
    name=settings.CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"},
)


# ---------------------------------------------------------
# Load all chunks currently stored in Chroma
# ---------------------------------------------------------

data = collection.get(
    include=["documents", "metadatas"]
)

ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]


print("=" * 70)
print("CHROMA GOLD CHUNK MAPPING")
print("=" * 70)
print(f"Total vectors: {len(ids)}")
print()


# ---------------------------------------------------------
# Gold evidence phrases
#
# These are based directly on your corpus.
# We are NOT using the embedding model to decide
# the gold labels.
# ---------------------------------------------------------

gold_rules = {

    "q1": [
        "probation period of six months",
        "six months from their joining date",
        "six-month period",
    ],

    "q2": [
        "seven calendar days of written notice",
        "seven calendar days",
    ],

    "q3": [
        "thirty calendar days of written notice",
        "thirty calendar days",
    ],

    "q4": [
        "9:30 AM to 6:30 PM",
        "one-hour lunch break",
    ],

    "q5": [
        "technical performance",
        "professional conduct",
        "attendance",
        "communication",
        "teamwork",
    ],

    "q6": [
        "last working day of each month",
        "salary is normally credited",
    ],

    "q7": [
        "performance reviews are normally conducted annually",
        "performance reviews",
        "annually",
    ],

    "q8": [
        "does not automatically guarantee a salary increase",
        "business performance",
        "budget",
        "management approval",
    ],

    "q9": [
        "approved business expenses",
        "valid receipts",
        "expense process",
    ],

    "q10": [
        "demonstrated capability",
        "sustained performance",
        "role requirements",
        "business needs",
        "availability of an appropriate position",
    ],

    "q11": [
        "eighteen paid annual leave days",
    ],

    "q12": [
        "twelve paid sick leave days",
    ],

    "q13": [
        "five working days in advance",
        "normal advance request period",
    ],

    "q14": [
        "public holidays",
        "separate from annual leave balances",
    ],

    "q15": [
        "submitting a leave request does not itself mean",
        "appropriate approval",
        "leave is approved",
    ],

    "q16": [
        "must not share passwords with colleagues",
        "share passwords with colleagues",
    ],

    "q17": [
        "unexpected requests for passwords",
        "potential phishing",
        "reported to the IT or security team",
    ],

    "q18": [
        "personal cloud storage",
        "unapproved AI tools",
        "personal cloud drives",
    ],

    "q19": [
        "lost company devices",
        "lost or stolen devices",
        "security incidents",
    ],

    "q20": [
        "confidentiality obligations may continue after employment ends",
        "continue to protect confidential information after leaving",
    ],
}


# ---------------------------------------------------------
# Find chunks containing the gold evidence
# ---------------------------------------------------------

def find_gold_chunks(terms):

    matches = []

    for chunk_id, document, metadata in zip(
        ids,
        documents,
        metadatas,
    ):

        if not document:
            continue

        text = document.lower()

        matched_terms = [
            term
            for term in terms
            if term.lower() in text
        ]

        if matched_terms:

            matches.append({
                "id": str(chunk_id),
                "source": (
                    metadata.get("source")
                    if metadata
                    else "unknown"
                ),
                "matched_terms": matched_terms,
                "text": document,
            })

    return matches


# ---------------------------------------------------------
# Load questions
# ---------------------------------------------------------

questions_path = os.path.join(
    "eval",
    "questions.json",
)

with open(
    questions_path,
    "r",
    encoding="utf-8",
) as f:
    questions = json.load(f)


# ---------------------------------------------------------
# Attach gold_chunk_ids
# ---------------------------------------------------------

for question in questions:

    qid = question["id"]

    terms = gold_rules.get(qid, [])

    matches = find_gold_chunks(terms)

    if not matches:

        print(f"WARNING: No gold chunk found for {qid}")
        question["gold_chunk_ids"] = []

        continue

    # Remove duplicate IDs
    unique_ids = []

    for match in matches:

        if match["id"] not in unique_ids:
            unique_ids.append(match["id"])

    question["gold_chunk_ids"] = unique_ids

    print(f"\n{qid}")
    print("-" * 70)

    print("Question:")
    print(question["question"])

    print("\nGold chunk IDs:")

    for match_id in unique_ids:
        print(match_id)

    print("\nMatched evidence:")

    for match in matches:

        print(
            f"Source: {match['source']}"
        )

        print(
            f"Matched: "
            f"{', '.join(match['matched_terms'])}"
        )


# ---------------------------------------------------------
# Save updated questions
# ---------------------------------------------------------

with open(
    questions_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        questions,
        f,
        indent=2,
        ensure_ascii=False,
    )


print()
print("=" * 70)
print("DONE")
print("=" * 70)
print(
    f"Updated: {questions_path}"
)