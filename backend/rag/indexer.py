"""
VELA — Indexer
Embeds fused chunks and upserts into Qdrant with rich metadata.
"""

import uuid
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION
from rag.embedder import get_embeddings, get_embedding_dimension
from agents.fusion_agent import FusedChunk


def get_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def ensure_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        dim = get_embedding_dimension()
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"[Indexer] Created collection '{QDRANT_COLLECTION}' dim={dim}")


def index_chunks(chunks: List[FusedChunk]) -> dict:
    """
    Embeds and upserts fused chunks into Qdrant.
    Returns summary dict.
    """
    if not chunks:
        return {"status": "empty", "total_chunks": 0}

    client = get_client()
    ensure_collection(client)

    texts = [c.fused_text for c in chunks]

    print(f"[Indexer] Embedding {len(texts)} chunks...")
    vectors = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vectors.extend(get_embeddings(batch))

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vectors[i],
            payload={
                "video_id": chunks[i].video_id,
                "chunk_index": chunks[i].chunk_index,
                "timestamp_sec": chunks[i].timestamp_sec,
                "timestamp_str": chunks[i].timestamp_str,
                "frame_path": chunks[i].frame_path,
                "visual_description": chunks[i].visual_description,
                "transcript_text": chunks[i].transcript_text,
                "fused_text": chunks[i].fused_text,
                "has_visual": chunks[i].has_visual,
                "has_transcript": chunks[i].has_transcript,
            },
        )
        for i in range(len(chunks))
    ]

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    print(f"[Indexer] Upserted {len(points)} points.")

    return {
        "status": "indexed",
        "total_chunks": len(points),
        "collection": QDRANT_COLLECTION,
    }
