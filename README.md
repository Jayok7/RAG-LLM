# 🌀 Skyrmion Scholar — RAG Demo

A **Retrieval-Augmented Generation** system that answers domain-specific questions about **spintronics** and **magnetic skyrmions**, grounded in curated arXiv papers.

## Architecture

```mermaid
flowchart LR
    A["📄 arXiv PDFs"] --> B["🔪 Chunker"]
    B --> C["🔢 Embeddings"]
    C --> D["📦 FAISS Index"]
    D --> E["🔍 Retriever"]
    E --> F["🤖 LLM"]
    F --> G["💬 Streamlit Chat"]
    style A fill:#1e1b4b,color:#e2e8f0
    style D fill:#312e81,color:#e2e8f0
    style F fill:#4338ca,color:#e2e8f0
    style G fill:#6366f1,color:#fff
```

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/skyrmion-scholar.git
cd skyrmion-scholar
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your OpenAI API key
```

### 3. Download papers

```bash
python download_papers.py
```

Downloads ~8 freely available arXiv PDFs on spintronics & skyrmionics.

### 4. Launch the app

```bash
streamlit run app.py
```

The app will automatically build the vector index on first launch if needed, or you can click **Build Index** in the sidebar.

## 🏠 Local-Only Mode (Ollama)

Don't want to use OpenAI? Run fully locally with [Ollama](https://ollama.ai):

```bash
# Install models
ollama pull llama3.2
ollama pull nomic-embed-text

# Set environment
echo "USE_OLLAMA=true" >> .env

# Launch
streamlit run app.py
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain |
| Embeddings | OpenAI `text-embedding-3-small` / Ollama `nomic-embed-text` |
| Vector Store | FAISS (local, persisted) |
| LLM | OpenAI `gpt-4o-mini` / Ollama `llama3.2` |
| PDF Parser | PyMuPDF |
| Chat UI | Streamlit |

## Project Structure

```
├── app.py                  # Streamlit chat interface
├── rag_engine.py           # Core RAG pipeline
├── download_papers.py      # arXiv PDF downloader
├── config.py               # Central configuration
├── papers/                 # Downloaded PDFs (gitignored)
├── vectorstore/            # FAISS index (gitignored)
├── requirements.txt
├── .env.example
└── README.md
```

## Papers Included

| arXiv ID | Topic |
|----------|-------|
| 1601.02538 | Topological properties & dynamics of skyrmions |
| 1906.04718 | 2020 Skyrmionics Roadmap |
| 2007.11711 | Magnetic skyrmions — advances & perspectives |
| 1304.1137 | Nucleation, stability & current-driven motion |
| 1510.07256 | Room-temperature skyrmions |
| 1711.07983 | Magnetic skyrmions review |
| 2004.00038 | Skyrmion electronics |
| 1801.10390 | Spin-orbit torque review |

## License

MIT
