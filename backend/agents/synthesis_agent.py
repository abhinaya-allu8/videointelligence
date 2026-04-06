"""
VELA — Synthesis Agent
Generates grounded, timestamped answers from retrieved video chunks.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional
import litellm
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import get_litellm_model_string, get_litellm_kwargs
from rag.retriever import RetrievedChunk

litellm.set_verbose = False

SYSTEM_PROMPT = """You are VELA, a Video Intelligence Assistant.
You answer questions about video content based on extracted frame descriptions and transcripts.

Rules:
1. Answer directly and confidently using the provided context.
2. Always include timestamps like [at 02:34] when referencing specific moments.
3. If asked about visual content, reference what was seen in the frames.
4. If asked about spoken content, reference the transcript.
5. Synthesize across multiple timestamps when relevant.
6. Write like a knowledgeable analyst who has watched the entire video.
"""

ANSWER_PROMPT = """
Video segments retrieved for your question:

{context}

---

Question: {question}

Answer with specific timestamps where relevant. Lead with the direct answer.
"""


@dataclass
class SynthesisResult:
    query: str
    answer: str
    citations: List[dict]
    model_used: str
    duration_seconds: float
    status: str
    error: Optional[str] = None


def run_synthesis(query: str, chunks: List[RetrievedChunk]) -> SynthesisResult:
    start = time.time()
    model = get_litellm_model_string()
    kwargs = get_litellm_kwargs()

    if not chunks:
        return SynthesisResult(
            query=query, answer="No relevant video segments found for this query.",
            citations=[], model_used=model,
            duration_seconds=round(time.time() - start, 2), status="no_context",
        )

    # Build context string
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Segment {i} — {chunk.timestamp_str}]\n"
            f"Visual: {chunk.visual_description}\n"
            f"Audio: {chunk.transcript_text or 'No speech detected'}"
        )
    context = "\n\n---\n\n".join(context_parts)

    citations = [
        {
            "index": i + 1,
            "timestamp_str": c.timestamp_str,
            "timestamp_sec": c.timestamp_sec,
            "frame_path": c.frame_path,
            "score": c.score,
            "preview": c.visual_description[:150],
        }
        for i, c in enumerate(chunks)
    ]

    try:
        response = litellm.completion(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ANSWER_PROMPT.format(context=context, question=query)},
            ],
            max_tokens=1024,
            temperature=0.1,
            **kwargs,
        )
        answer = response.choices[0].message.content.strip()
        return SynthesisResult(
            query=query, answer=answer, citations=citations,
            model_used=model, duration_seconds=round(time.time() - start, 2), status="success",
        )
    except Exception as e:
        return SynthesisResult(
            query=query, answer="", citations=citations, model_used=model,
            duration_seconds=round(time.time() - start, 2), status="failed", error=str(e),
        )
