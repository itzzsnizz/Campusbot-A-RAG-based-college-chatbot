"""Centralized configuration loaded from .env and environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Application settings for ingestion, retrieval, and generation."""

    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()

    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    CHROMA_PERSIST_DIR: str = str((BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "./college_vector_db")).resolve())
    BM25_INDEX_PATH: str = str((BASE_DIR / os.getenv("BM25_INDEX_PATH", "./college_vector_db/bm25_index.pkl")).resolve())
    COLLECTION_NAME: str = "college_knowledge_base"

    COLLEGE_NAME: str = os.getenv("COLLEGE_NAME", "ABC Institute of Technology").strip()
    ADMISSIONS_EMAIL: str = os.getenv("ADMISSIONS_EMAIL", "admissions@college.edu").strip()
    ADMISSIONS_PHONE: str = os.getenv("ADMISSIONS_PHONE", "+91-XXX-XXXXXXX").strip()

    SOURCES_CONFIG_PATH: Path = BASE_DIR / "sources.json"
    LOCAL_PDF_DIR: Path = BASE_DIR / "data" / "pdfs"
    RAW_DOCS_DIR: Path = BASE_DIR / "data" / "raw_docs"
    DEMO_DOCS_DIR: Path = BASE_DIR / "data" / "demo_docs"
    CUSTOM_DOCS_DIR: Path = BASE_DIR / "data" / "custom_docs"


settings = Settings()
