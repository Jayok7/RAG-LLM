"""
Streamlit chat interface for the Spintronics & Skyrmionics RAG system.
"""
import streamlit as st
from pathlib import Path

from config import PAPERS_DIR, VECTORSTORE_DIR
from rag_engine import (
    load_documents,
    chunk_documents,
    build_vectorstore,
    load_vectorstore,
    get_rag_chain,
    query,
)


# ── Page config ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Skyrmion Scholar",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero header ────────────────────────────────────── */
    .hero-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-header h1 {
        background: linear-gradient(90deg, #6ee7b7, #3b82f6, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .hero-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* ── Sidebar ────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a, #1e1b4b);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #cbd5e1;
        font-size: 0.85rem;
    }

    /* ── Paper cards ────────────────────────────────────── */
    .paper-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.4rem;
        font-size: 0.8rem;
        color: #e2e8f0;
        transition: all 0.2s ease;
    }
    .paper-card:hover {
        background: rgba(99, 102, 241, 0.12);
        border-color: rgba(99, 102, 241, 0.3);
    }

    /* ── Starter chips ──────────────────────────────────── */
    .chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 1rem 0;
    }

    /* ── Source badges ───────────────────────────────────── */
    .source-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 20px;
        padding: 0.2rem 0.65rem;
        font-size: 0.72rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        font-weight: 500;
    }

    /* ── Chat bubble styling ────────────────────────────── */
    .stChatMessage {
        border-radius: 12px !important;
    }

    /* ── Status indicator ───────────────────────────────── */
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
    }
    .status-dot.green { background: #22c55e; box-shadow: 0 0 6px #22c55e88; }
    .status-dot.yellow { background: #eab308; box-shadow: 0 0 6px #eab30888; }
    .status-dot.red { background: #ef4444; box-shadow: 0 0 6px #ef444488; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌀 Skyrmion Scholar")
    st.markdown("---")

    # Status indicator
    papers_exist = PAPERS_DIR.exists() and any(PAPERS_DIR.glob("*.pdf"))
    index_exists = VECTORSTORE_DIR.exists()

    if papers_exist and index_exists:
        st.markdown(
            '<span class="status-dot green"></span> **System Ready**',
            unsafe_allow_html=True,
        )
    elif papers_exist:
        st.markdown(
            '<span class="status-dot yellow"></span> **Index not built**',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-dot red"></span> **No papers loaded**',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Paper list
    st.markdown("### 📚 Loaded Papers")
    if papers_exist:
        pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))
        for pdf in pdf_files:
            name = pdf.stem.replace("_", " ")
            size_mb = pdf.stat().st_size / (1024 * 1024)
            st.markdown(
                f'<div class="paper-card">📄 {name}<br/>'
                f'<span style="color:#64748b;font-size:0.7rem;">{size_mb:.1f} MB</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Run `python download_papers.py` to fetch papers.")

    st.markdown("---")

    # Build / Rebuild index
    if papers_exist:
        rebuild_label = "🔄 Rebuild Index" if index_exists else "🔨 Build Index"
        if st.button(rebuild_label, use_container_width=True):
            with st.spinner("Building vector index..."):
                docs = load_documents()
                chunks = chunk_documents(docs)
                vs = build_vectorstore(chunks)
                st.session_state["vectorstore"] = vs
                st.session_state.pop("rag_chain", None)  # Force chain rebuild
                st.success("✅ Index built successfully!")
                st.rerun()

    st.markdown("---")
    st.markdown(
        "<p style='font-size:0.7rem;color:#475569;text-align:center;'>"
        "Built with LangChain • FAISS • Streamlit</p>",
        unsafe_allow_html=True,
    )


# ── Main area ────────────────────────────────────────────────────────────

# Hero header
st.markdown(
    '<div class="hero-header">'
    '<h1>🌀 Skyrmion Scholar</h1>'
    '<p>Ask questions about spintronics &amp; magnetic skyrmions — '
    'answers grounded in curated arXiv papers</p>'
    '</div>',
    unsafe_allow_html=True,
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "rag_chain" not in st.session_state:
    st.session_state["rag_chain"] = None


def _ensure_chain():
    """Lazily load the RAG chain."""
    if st.session_state["rag_chain"] is None:
        if not index_exists:
            return None
        vs = load_vectorstore()
        st.session_state["rag_chain"] = get_rag_chain(vs)
    return st.session_state["rag_chain"]


# Starter questions (shown when chat is empty)
STARTER_QUESTIONS = [
    "What is a magnetic skyrmion?",
    "How do spin-orbit torques move skyrmions?",
    "What are the challenges for skyrmion-based racetrack memory?",
    "Explain the topological Hall effect in skyrmion systems.",
    "What materials host room-temperature skyrmions?",
]

if not st.session_state["messages"]:
    st.markdown("#### 💡 Try asking:")
    cols = st.columns(min(len(STARTER_QUESTIONS), 3))
    for i, q in enumerate(STARTER_QUESTIONS):
        with cols[i % 3]:
            if st.button(f"🔬 {q}", key=f"starter_{i}", use_container_width=True):
                st.session_state["messages"].append({"role": "user", "content": q})
                st.rerun()


# Render chat history
for msg in st.session_state["messages"]:
    avatar = "🧑‍🔬" if msg["role"] == "user" else "🌀"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"], unsafe_allow_html=True)
        if msg.get("sources"):
            source_html = " ".join(
                f'<span class="source-badge">📄 {s}</span>'
                for s in msg["sources"]
            )
            st.markdown(source_html, unsafe_allow_html=True)


# Chat input
if user_input := st.chat_input("Ask about spintronics & skyrmions..."):
    # Add user message
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍🔬"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant", avatar="🌀"):
        chain = _ensure_chain()

        if chain is None:
            error_msg = (
                "⚠️ **No vector index found.** Please:\n\n"
                "1. Run `python download_papers.py` to fetch papers\n"
                "2. Click **Build Index** in the sidebar\n"
                "3. Try asking again!"
            )
            st.markdown(error_msg)
            st.session_state["messages"].append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )
        else:
            with st.spinner("🔍 Searching papers..."):
                result = query(user_input, chain)

            st.markdown(result["answer"])

            # Source badges
            if result["sources"]:
                source_html = " ".join(
                    f'<span class="source-badge">📄 {s}</span>'
                    for s in result["sources"]
                )
                st.markdown(source_html, unsafe_allow_html=True)

            st.session_state["messages"].append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            })
