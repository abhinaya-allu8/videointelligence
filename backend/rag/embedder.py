"""VELA — Embedder (reused pattern from EDIS)"""

from typing import List
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import EMBEDDING_PROVIDER, EMBEDDING_MODEL, OLLAMA_BASE_URL, OPENAI_API_KEY


def get_embedding(text: str) -> List[float]:
    return get_embeddings([text])[0]


def get_embeddings(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    if EMBEDDING_PROVIDER == "ollama":
        return _ollama_embed(texts)
    elif EMBEDDING_PROVIDER == "openai":
        return _openai_embed(texts)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER}")


def _ollama_embed(texts: List[str]) -> List[List[float]]:
    import requests
    vectors = []
    for text in texts:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=60,
        )
        r.raise_for_status()
        vectors.append(r.json()["embedding"])
    return vectors


def _openai_embed(texts: List[str]) -> List[List[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def get_embedding_dimension() -> int:
    dims = {
        "nomic-embed-text": 768, "mxbai-embed-large": 1024, "bge-m3": 1024,
        "text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536,
    }
    return dims.get(EMBEDDING_MODEL) or len(get_embedding("probe"))
