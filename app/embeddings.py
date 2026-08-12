import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = []

    for text in texts:
        result = client.models.embed_content(
            model=os.getenv(
                "EMBEDDING_MODEL",
                "gemini-embedding-2"
            ),
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=int(
                    os.getenv("EMBEDDING_DIM", "1536")
                )
            ),
        )

        vectors.append(result.embeddings[0].values)

    return vectors


def embed_query(text: str) -> list[float]:
    result = client.models.embed_content(
        model=os.getenv(
            "EMBEDDING_MODEL",
            "gemini-embedding-2"
        ),
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=int(
                os.getenv("EMBEDDING_DIM", "1536")
            )
        ),
    )

    return result.embeddings[0].values