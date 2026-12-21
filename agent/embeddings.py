"""Turn text into embedding vectors (OpenAI)."""

import numpy as np

from agent.config import EMBEDDING_DIM, EMBEDDING_MODEL
from agent.llm import client

BATCH_SIZE = 100  # texts per API call


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts. Returns vectors in the same order as the input."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = [t.replace("\n", " ").strip() or " " for t in texts[i : i + BATCH_SIZE]]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        # Sort by index to be sure the order matches the input
        vectors.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))

    for v in vectors:
        if len(v) != EMBEDDING_DIM:
            raise ValueError(f"Expected {EMBEDDING_DIM} dimensions, got {len(v)}. Check EMBEDDING_MODEL.")
    return vectors


def embed_text(text: str) -> list[float]:
    """Embed a single text (e.g. a user question)."""
    return embed_texts([text])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Only used for the quick test; real search uses pgvector inside Postgres."""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    texts = ["total revenue", "how much money did we make", "what is the weather today"]
    revenue, money, weather = embed_texts(texts)

    print("Vector length:", len(revenue))
    print(f"'total revenue' vs 'how much money did we make': {cosine_similarity(revenue, money):.3f}")
    print(f"'total revenue' vs 'what is the weather today':  {cosine_similarity(revenue, weather):.3f}")