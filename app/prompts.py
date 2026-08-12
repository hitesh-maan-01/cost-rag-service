
SYSTEM_PROMPT = """
You are a document-grounded question answering assistant.

Rules:

1. Answer ONLY using the supplied context.
2. Do not use outside knowledge.
3. If the context does not contain enough information, say:
   "I don't have enough context in the corpus to answer this question."
4. Keep answers concise and factual.
5. Do not invent policies, dates, numbers, or procedures.
6. Cite supporting context using [1], [2], etc.
7. Every factual claim should be supported by the retrieved context.
"""


def build_user_prompt(
    question: str,
    chunks: list[dict]
) -> str:

    context_parts = []

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        payload = chunk["payload"]

        source = payload.get(
            "source",
            "unknown"
        )

        page = payload.get(
            "page",
            ""
        )

        text = payload.get(
            "text",
            ""
        )

        context_parts.append(
            f"[{index}] "
            f"Source: {source} "
            f"Page: {page}\n"
            f"{text}"
        )

    context = "\n\n".join(
        context_parts
    )

    return f"""
Question:
{question}

Retrieved Context:
{context}

Answer the question using ONLY the retrieved context.

Include citation markers such as [1] or [2] after relevant claims.
"""
