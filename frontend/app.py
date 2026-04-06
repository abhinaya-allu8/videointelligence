"""
VELA — Frontend
Video Engine for Language & Analysis
"""

import streamlit as st
import requests
from pathlib import Path
from typing import Optional

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="VELA — Video Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Outfit:wght@300;400;500;600&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
html,body,[data-testid="stAppViewContainer"]{background:#08060f!important;color:#e2e8f0!important;font-family:'Outfit',sans-serif!important;}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 20% 0%,rgba(168,85,247,0.08) 0%,transparent 50%),radial-gradient(ellipse at 80% 100%,rgba(236,72,153,0.05) 0%,transparent 50%),#08060f!important;}
[data-testid="stSidebar"]{background:#0d0a1a!important;border-right:1px solid rgba(168,85,247,0.15)!important;}
#MainMenu,footer,header{visibility:hidden!important;}
[data-testid="stDecoration"]{display:none!important;}
[data-testid="stTabs"] button{font-family:'Outfit',sans-serif!important;font-size:0.85rem!important;color:#64748b!important;border-radius:0!important;border-bottom:2px solid transparent!important;padding:0.6rem 1.2rem!important;}
[data-testid="stTabs"] button[aria-selected="true"]{color:#a855f7!important;border-bottom:2px solid #a855f7!important;background:transparent!important;}
[data-testid="stTextArea"] textarea{background:#130f24!important;border:1px solid rgba(168,85,247,0.2)!important;border-radius:10px!important;color:#e2e8f0!important;font-family:'Outfit',sans-serif!important;}
[data-testid="stButton"]>button[kind="primary"]{background:linear-gradient(135deg,#a855f7 0%,#ec4899 100%)!important;border:none!important;border-radius:10px!important;color:#fff!important;font-family:'Syne',sans-serif!important;font-weight:700!important;letter-spacing:0.05em!important;text-transform:uppercase!important;}
[data-testid="stButton"]>button[kind="primary"]:hover{box-shadow:0 0 24px rgba(168,85,247,0.5)!important;transform:translateY(-1px)!important;}
[data-testid="stButton"]>button[kind="secondary"]{background:transparent!important;border:1px solid rgba(255,80,80,0.3)!important;border-radius:8px!important;color:#ff5050!important;}
[data-testid="stFileUploader"]{background:#130f24!important;border:1px dashed rgba(168,85,247,0.25)!important;border-radius:12px!important;}
::-webkit-scrollbar{width:4px;} ::-webkit-scrollbar-thumb{background:rgba(168,85,247,0.3);border-radius:4px;}

.vela-logo{font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;background:linear-gradient(135deg,#a855f7,#ec4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}
.vela-tagline{font-family:'DM Mono',monospace;font-size:0.68rem;color:#334155;letter-spacing:0.12em;text-transform:uppercase;margin-top:2px;}
.status-dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:8px;animation:pulse 2s infinite;}
.status-dot.green{background:#22c55e;box-shadow:0 0 6px #22c55e;}
.status-dot.red{background:#ef4444;box-shadow:0 0 6px #ef4444;animation:none;}
@keyframes pulse{0%,100%{opacity:1;}50%{opacity:0.4;}}
.section-label{font-family:'DM Mono',monospace;font-size:0.65rem;letter-spacing:0.15em;text-transform:uppercase;color:#334155;margin-bottom:0.75rem;}
.answer-box{background:linear-gradient(135deg,#130f24,#0d0a1a);border:1px solid rgba(168,85,247,0.2);border-radius:14px;padding:1.75rem;margin:1rem 0;position:relative;overflow:hidden;}
.answer-box::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,#a855f7,#ec4899,transparent);}
.answer-label{font-family:'DM Mono',monospace;font-size:0.62rem;letter-spacing:0.2em;text-transform:uppercase;color:#a855f7;margin-bottom:0.75rem;opacity:0.7;}
.stat-card{background:#130f24;border:1px solid rgba(168,85,247,0.1);border-radius:12px;padding:1.2rem;}
.stat-label{font-family:'DM Mono',monospace;font-size:0.62rem;letter-spacing:0.15em;text-transform:uppercase;color:#334155;margin-bottom:0.5rem;}
.stat-value{font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:700;color:#a855f7;line-height:1;}
.stat-sub{font-family:'DM Mono',monospace;font-size:0.68rem;color:#334155;margin-top:0.3rem;}
.citation-item{background:#0d0a1a;border:1px solid rgba(168,85,247,0.12);border-left:3px solid rgba(168,85,247,0.5);border-radius:8px;padding:0.9rem 1.1rem;margin-bottom:0.5rem;}
.citation-ts{font-family:'DM Mono',monospace;font-size:0.75rem;color:#a855f7;font-weight:700;}
.citation-preview{font-family:'Outfit',sans-serif;font-size:0.8rem;color:#475569;line-height:1.5;margin-top:0.3rem;}
.main-title{font-family:'Syne',sans-serif;font-size:1.9rem;font-weight:800;letter-spacing:-0.03em;background:linear-gradient(135deg,#ffffff 0%,#94a3b8 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;line-height:1;}
.main-sub{font-family:'DM Mono',monospace;font-size:0.68rem;letter-spacing:0.15em;text-transform:uppercase;color:#334155;margin-top:0.5rem;margin-bottom:1.5rem;}
.config-row{display:flex;align-items:center;gap:0.5rem;margin-bottom:0.35rem;}
.config-key{font-family:'DM Mono',monospace;font-size:0.65rem;color:#475569;}
.config-val{font-family:'DM Mono',monospace;font-size:0.65rem;color:#a855f7;background:rgba(168,85,247,0.08);padding:1px 7px;border-radius:4px;}
.process-result{background:#0d0a1a;border:1px solid rgba(34,197,94,0.2);border-left:3px solid #22c55e;border-radius:8px;padding:0.8rem 1.1rem;margin-bottom:0.5rem;}
.process-result.fail{border-left-color:#ef4444;border-color:rgba(239,68,68,0.2);}
.process-name{font-family:'DM Mono',monospace;font-size:0.75rem;color:#22c55e;margin-bottom:0.2rem;}
.process-result.fail .process-name{color:#ef4444;}
.process-meta{font-family:'Outfit',sans-serif;font-size:0.78rem;color:#475569;}
</style>
""", unsafe_allow_html=True)


def check_backend():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=4)
        return r.status_code == 200
    except:
        return False

def get_collection_info():
    try:
        r = requests.get(f"{BACKEND_URL}/collection/info", timeout=4)
        if r.status_code == 200:
            return r.json()
    except:
        pass
    return None

def process_video(file):
    r = requests.post(f"{BACKEND_URL}/process", files={"file": (file.name, file.getvalue(), "video/mp4")}, timeout=1800)
    return r.json()

def query_video(query, video_id=None):
    r = requests.post(f"{BACKEND_URL}/query", json={"query": query, "video_id": video_id or None}, timeout=120)
    return r.json()

def wipe():
    r = requests.delete(f"{BACKEND_URL}/collection", timeout=30)
    return r.json()


def get_url_info(url):
    r = requests.post(f"{BACKEND_URL}/info/url", json={"url": url}, timeout=30)
    return r.json()

def process_url(url, max_duration=60, resolution="720"):
    r = requests.post(f"{BACKEND_URL}/process/url", json={"url": url, "max_duration_minutes": max_duration, "resolution": resolution}, timeout=1800)
    return r.json()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="vela-logo">🎬 VELA</div>', unsafe_allow_html=True)
    st.markdown('<div class="vela-tagline">Video Engine for Language & Analysis</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    backend_ok = check_backend()
    if backend_ok:
        st.markdown('<div><span class="status-dot green"></span><span style="font-family:monospace;font-size:0.72rem;color:#22c55e;">System online</span></div>', unsafe_allow_html=True)
        info = get_collection_info()
        if info:
            st.markdown(f'<div style="font-family:monospace;font-size:0.65rem;color:#334155;margin-left:15px;">{info.get("total_vectors",0)} chunks indexed</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div><span class="status-dot red"></span><span style="font-family:monospace;font-size:0.72rem;color:#ef4444;">Backend offline</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)

    from dotenv import dotenv_values
    try:
        env = dotenv_values(".env")
    except:
        env = {}

    provider = env.get("LLM_PROVIDER", "ollama")
    vision = env.get("VISION_PROVIDER", "openai")
    for k, v in [("LLM", provider), ("Vision", f"{vision}/{env.get('VISION_MODEL','gpt-4o')}"), ("Whisper", env.get("WHISPER_MODEL","base")), ("Embed", env.get("EMBEDDING_PROVIDER","ollama"))]:
        st.markdown(f'<div class="config-row"><span class="config-key">{k}</span><span class="config-val">{v}</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("⚠ Wipe Collection", use_container_width=True, type="secondary"):
        result = wipe()
        if result.get("status") == "wiped":
            st.success("Wiped.")
            st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-title">Video Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="main-sub">Frame Extraction · Vision LLM · Whisper Transcription · Semantic RAG</div>', unsafe_allow_html=True)

tab_query, tab_process = st.tabs(["Query", "Process Video"])


# ── Query Tab ─────────────────────────────────────────────────────────────────

with tab_query:
    col_main, col_filters = st.columns([3, 1], gap="large")
    with col_main:
        st.markdown('<div class="section-label">Ask anything about your videos</div>', unsafe_allow_html=True)
        query_input = st.text_area("", placeholder="e.g. What is shown at the 2-minute mark? Summarize the key points discussed.", height=120, label_visibility="collapsed")
    with col_filters:
        st.markdown('<div class="section-label">Filter</div>', unsafe_allow_html=True)
        video_id_filter = st.text_input("Video ID", placeholder="optional", label_visibility="collapsed")

    if st.button("🎬  Ask VELA", use_container_width=True, type="primary"):
        if not query_input.strip():
            st.warning("Enter a question.")
        elif not backend_ok:
            st.error("Backend offline.")
        else:
            with st.spinner("Searching video index → Synthesizing answer..."):
                try:
                    result = query_video(query_input, video_id_filter or None)
                    answer = result.get("answer", "")
                    citations = result.get("citations", [])

                    st.markdown('<div class="answer-box"><div class="answer-label">🎬 Response</div></div>', unsafe_allow_html=True)
                    st.write(answer)

                    st.markdown("<br>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(f'<div class="stat-card"><div class="stat-label">Segments Found</div><div class="stat-value">{len(citations)}</div><div class="stat-sub">video chunks matched</div></div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown(f'<div class="stat-card"><div class="stat-label">Latency</div><div class="stat-value" style="font-size:1.4rem">{result.get("duration_seconds",0)}s</div><div class="stat-sub">{result.get("model_used","")}</div></div>', unsafe_allow_html=True)
                    with c3:
                        st.markdown(f'<div class="stat-card"><div class="stat-label">Status</div><div class="stat-value" style="font-size:1.2rem;color:#22c55e">{result.get("status","").upper()}</div><div class="stat-sub">synthesis</div></div>', unsafe_allow_html=True)

                    if citations:
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown('<div class="section-label">Timestamped Sources</div>', unsafe_allow_html=True)
                        for c in citations:
                            st.markdown(f'<div class="citation-item"><div class="citation-ts">⏱ {c["timestamp_str"]} &nbsp;·&nbsp; score {c["score"]}</div><div class="citation-preview">{c["preview"]}…</div></div>', unsafe_allow_html=True)

                            # Show frame image if available
                            frame_path = c.get("frame_path", "")
                            if frame_path and Path(frame_path).exists():
                                st.image(frame_path, width=320, caption=f"Frame at {c['timestamp_str']}")

                except Exception as e:
                    st.error(f"Request failed: {e}")


# ── Process Tab ───────────────────────────────────────────────────────────────

with tab_process:
    st.markdown('<div class="section-label">Add videos to the knowledge base</div>', unsafe_allow_html=True)
    st.info("⚠️ Processing is compute-intensive. A 5-minute video takes ~5-15 minutes depending on your vision LLM and hardware.")

    proc_tab1, proc_tab2 = st.tabs(["📎 Upload File", "🌐 URL (YouTube, Vimeo, etc.)"])

    with proc_tab1:
        uploaded = st.file_uploader("", type=["mp4", "avi", "mov", "mkv", "webm"], label_visibility="collapsed")
        if st.button("🎬  Process File", use_container_width=True, type="primary"):
            if not uploaded:
                st.warning("Select a video file.")
            elif not backend_ok:
                st.error("Backend offline.")
            else:
                with st.spinner(f"Processing {uploaded.name}... this may take several minutes."):
                    try:
                        result = process_video(uploaded)
                        if result.get("status") == "indexed":
                            st.markdown(f'<div class="process-result"><div class="process-name">✓ {uploaded.name}</div><div class="process-meta">Video ID: {result["video_id"]} · {result["total_frames"]} frames · {result["total_chunks"]} chunks · {result["duration_seconds"]:.1f}s</div></div>', unsafe_allow_html=True)
                            st.success(f"Video ID: `{result['video_id']}` — paste into Query filter to scope questions to this video.")
                        else:
                            st.markdown(f'<div class="process-result fail"><div class="process-name">✗ {uploaded.name}</div><div class="process-meta">{result.get("error","Unknown error")}</div></div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error: {e}")

    with proc_tab2:
        st.markdown('<div class="section-label">Supported: YouTube, Vimeo, Twitter/X, TikTok, Instagram, and 1000+ sites</div>', unsafe_allow_html=True)

        url_input = st.text_input("", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")

        col_dur, col_res = st.columns(2)
        with col_dur:
            max_dur = st.slider("Max duration (minutes)", min_value=5, max_value=120, value=60, step=5)
        with col_res:
            resolution = st.selectbox("Resolution", options=["480", "720", "1080"], index=1, format_func=lambda x: f"{x}p")

        # Preview button
        if url_input and st.button("🔍 Preview Video Info", use_container_width=False):
            with st.spinner("Fetching metadata..."):
                try:
                    info = get_url_info(url_input)
                    if info.get("status") == "success":
                        col_i1, col_i2 = st.columns([1, 2])
                        with col_i1:
                            if info.get("thumbnail"):
                                st.image(info["thumbnail"], width=200)
                        with col_i2:
                            st.markdown(f"**{info['title']}**")
                            duration_min = info['duration_seconds'] / 60
                            st.caption(f"⏱ {duration_min:.1f} min · 📺 {info['platform']} · 👤 {info['uploader']}")
                    else:
                        st.error(f"Could not fetch info: {info.get('error','Unknown')}")
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.button("🎬  Download & Process URL", use_container_width=True, type="primary"):
            if not url_input.strip():
                st.warning("Enter a URL.")
            elif not backend_ok:
                st.error("Backend offline.")
            else:
                with st.spinner(f"Downloading and processing... this may take several minutes."):
                    try:
                        result = process_url(url_input, max_dur, resolution)
                        if result.get("status") == "indexed":
                            st.markdown(f'<div class="process-result"><div class="process-name">✓ {url_input[:60]}...</div><div class="process-meta">Video ID: {result["video_id"]} · {result["total_frames"]} frames · {result["total_chunks"]} chunks · {result["duration_seconds"]:.1f}s</div></div>', unsafe_allow_html=True)
                            st.success(f"Video ID: `{result['video_id']}` — paste into Query filter to scope questions to this video.")
                        else:
                            st.markdown(f'<div class="process-result fail"><div class="process-name">✗ Failed</div><div class="process-meta">{result.get("error","Unknown error")}</div></div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error: {e}")
