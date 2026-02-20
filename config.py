"""
Central configuration for the RAG pipeline.
"""
import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PAPERS_DIR = BASE_DIR / "papers"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# ── Chunking ─────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Model settings ───────────────────────────────────────────────────────
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"

# OpenAI (default)
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_LLM_MODEL = "gpt-4o-mini"

# Ollama (local fallback)
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_LLM_MODEL = "llama3.2"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Retrieval ────────────────────────────────────────────────────────────
RETRIEVER_K = 4  # Number of chunks to retrieve

# ── arXiv papers to download ────────────────────────────────────────────
ARXIV_PAPERS = {
    "1601.02538": "Nagaosa_Tokura_Topological_Skyrmions.pdf",
    "1906.04718": "Back_et_al_2020_Skyrmionics_Roadmap.pdf",
    "2007.11711": "Fert_et_al_Skyrmion_Advances.pdf",
    "1304.1137":  "Sampaio_et_al_Skyrmion_Motion.pdf",
    "1510.07256": "Jiang_et_al_Room_Temp_Skyrmions.pdf",
    "1711.07983": "Fert_Reyren_Cros_Skyrmion_Review.pdf",
    "2004.00038": "Zhang_et_al_Skyrmion_Electronics.pdf",
    "1801.10390": "Manchon_et_al_SOT_Review.pdf",
}
