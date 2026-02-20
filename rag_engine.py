"""
Core RAG pipeline: load → chunk → embed → retrieve → answer.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from config import (
    PAPERS_DIR,
    VECTORSTORE_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVER_K,
    USE_OLLAMA,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_LLM_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    OLLAMA_LLM_MODEL,
    OLLAMA_BASE_URL,
)


# ── Prompt ───────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """You are an expert research assistant specialising in \
spintronics and magnetic skyrmions.

Use ONLY the context below to answer the question. If the context does not \
contain enough information, say "I don't have enough information in the loaded \
papers to answer this."

Always cite which paper(s) your answer is based on by mentioning the source \
filename.

Context:
{context}

Question: {question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_embeddings():
    """Return the appropriate embedding model."""
    if USE_OLLAMA:
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)


def _get_llm():
    """Return the appropriate LLM."""
    if USE_OLLAMA:
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=OLLAMA_LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1,
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_LLM_MODEL,
            temperature=0.1,
        )


# ── Pipeline functions ──────────────────────────────────────────────────

def load_documents() -> list:
    """Load all PDFs from the papers directory."""
    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {PAPERS_DIR}. "
            "Run `python download_papers.py` first."
        )

    all_docs = []
    for pdf_path in pdf_files:
        print(f"  📄 Loading: {pdf_path.name}")
        loader = PyMuPDFLoader(str(pdf_path))
        docs = loader.load()
        # Tag each doc with a cleaner source name
        for doc in docs:
            doc.metadata["source"] = pdf_path.name
        all_docs.extend(docs)

    print(f"  → Loaded {len(all_docs)} pages from {len(pdf_files)} papers")
    return all_docs


def chunk_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"  → Created {len(chunks)} chunks "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def build_vectorstore(chunks: list) -> FAISS:
    """Embed chunks and persist a FAISS index to disk."""
    print("  🔢 Embedding chunks (this may take a minute)...")
    embeddings = _get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"  ✅ Vector store saved to {VECTORSTORE_DIR}")
    return vectorstore


def load_vectorstore() -> FAISS:
    """Load a persisted FAISS index from disk."""
    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            f"No vector store found at {VECTORSTORE_DIR}. "
            "Build it first with build_vectorstore()."
        )
    embeddings = _get_embeddings()
    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_retriever(vectorstore: FAISS = None):
    """Return a retriever from the vector store."""
    if vectorstore is None:
        vectorstore = load_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )


def get_rag_chain(vectorstore: FAISS = None):
    """Build and return the full RAG chain."""
    retriever = get_retriever(vectorstore)
    llm = _get_llm()

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain


def query(question: str, chain=None) -> dict:
    """
    Ask a question and return the answer + sources.

    Returns:
        dict with keys: "answer", "sources" (list of source filenames)
    """
    if chain is None:
        chain = get_rag_chain()

    result = chain.invoke({"query": question})

    # Extract unique source filenames
    sources = list({
        doc.metadata.get("source", "Unknown")
        for doc in result.get("source_documents", [])
    })

    return {
        "answer": result["result"],
        "sources": sorted(sources),
        "source_documents": result.get("source_documents", []),
    }


# ── CLI test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Engine — Quick Test")
    print("=" * 60)

    # Build index if it doesn't exist
    if not VECTORSTORE_DIR.exists():
        print("\n📦 Building vector store...")
        docs = load_documents()
        chunks = chunk_documents(docs)
        build_vectorstore(chunks)

    print("\n🔍 Running test query...")
    result = query("What is a magnetic skyrmion and why is it useful?")
    print(f"\n💬 Answer:\n{result['answer']}")
    print(f"\n📚 Sources: {', '.join(result['sources'])}")
