"""
VELA — Config
Central config. All env-driven. Single source of truth.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── LLM ─────────────────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")


def get_litellm_model_string() -> str:
    if LLM_PROVIDER == "openai":
        return OPENAI_MODEL
    elif LLM_PROVIDER == "anthropic":
        return f"anthropic/{ANTHROPIC_MODEL}"
    elif LLM_PROVIDER == "ollama":
        return f"ollama/{OLLAMA_MODEL}"
    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")


def get_litellm_kwargs() -> dict:
    if LLM_PROVIDER == "openai":
        return {"api_key": OPENAI_API_KEY}
    elif LLM_PROVIDER == "anthropic":
        return {"api_key": ANTHROPIC_API_KEY}
    elif LLM_PROVIDER == "ollama":
        return {"api_base": OLLAMA_BASE_URL}
    return {}


# ─── Vision LLM ──────────────────────────────────────────────────────────────
VISION_PROVIDER = os.getenv("VISION_PROVIDER", "openai").lower()
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "llava")


def get_vision_model_string() -> str:
    if VISION_PROVIDER == "openai":
        return VISION_MODEL
    elif VISION_PROVIDER == "ollama":
        return f"ollama/{OLLAMA_VISION_MODEL}"
    raise ValueError(f"Unsupported VISION_PROVIDER: {VISION_PROVIDER}")


def get_vision_kwargs() -> dict:
    if VISION_PROVIDER == "openai":
        return {"api_key": OPENAI_API_KEY}
    elif VISION_PROVIDER == "ollama":
        return {"api_base": OLLAMA_BASE_URL}
    return {}


# ─── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# ─── Qdrant ───────────────────────────────────────────────────────────────────
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "vela_videos")

# ─── Frame Extraction ─────────────────────────────────────────────────────────
FRAMES_DIR = os.getenv("FRAMES_DIR", "./frames")
FRAME_SAMPLE_RATE = int(os.getenv("FRAME_SAMPLE_RATE", 1))
SCENE_THRESHOLD = float(os.getenv("SCENE_THRESHOLD", 27.0))
MAX_FRAMES_PER_VIDEO = int(os.getenv("MAX_FRAMES_PER_VIDEO", 300))

# ─── Whisper ──────────────────────────────────────────────────────────────────
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# ─── Retrieval ────────────────────────────────────────────────────────────────
TOP_K = int(os.getenv("TOP_K", 10))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", 4))
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
