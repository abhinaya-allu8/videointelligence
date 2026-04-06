"""
VELA — Retriever
Semantic search + cross-encoder reranking over indexed video chunks.
"""

from dataclasses import dataclass
from typing import List, Optional
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, TOP_K, RERANK_TOP_N, RERANKER_MODEL
from rag.embedder import get_embedding


@dataclass
class RetrievedChunk:
    fused_text: str
    visual_description: str
    transcript_text: str
    timestamp_sec: float
    timestamp_str: str
    frame_path: str
    video_id: str
    chunk_index: int
    score: float


_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def retrieve(
    query: str,
    video_id: Optional[str] = None,
    top_k: int = TOP_K,
    top_n: int = RERANK_TOP_N,
) -> List[RetrievedChunk]:
    """
    Retrieves and reranks video chunks for a query.

    Args:
        query: User question.
        video_id: Optional filter to scope to a specific video.
        top_k: Chunks to retrieve before reranking.
        top_n: Chunks to keep after reranking.

    Returns:
        List of RetrievedChunk sorted by relevance.
    """
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    query_vector = get_embedding(query)

    qdrant_filter = None
    if video_id:
        qdrant_filter = Filter(
            must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
        )

    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=top_k,
        with_payload=True,
    )

    chunks = []
    for hit in response.points:
        p = hit.payload or {}
        chunks.append(RetrievedChunk(
            fused_text=p.get("fused_text", ""),
            visual_description=p.get("visual_description", ""),
            transcript_text=p.get("transcript_text", ""),
            timestamp_sec=p.get("timestamp_sec", 0),
            timestamp_str=p.get("timestamp_str", "00:00"),
            frame_path=p.get("frame_path", ""),
            video_id=p.get("video_id", ""),
            chunk_index=p.get("chunk_index", 0),
            score=round(hit.score, 4),
        ))

    if not chunks:
        return []

    # Cross-encoder reranking
    model = _get_reranker()
    pairs = [(query, c.fused_text) for c in chunks]
    scores = model.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)

    result = []
    for chunk, score in ranked[:top_n]:
        chunk.score = round(float(score), 4)
        result.append(chunk)

    return result
