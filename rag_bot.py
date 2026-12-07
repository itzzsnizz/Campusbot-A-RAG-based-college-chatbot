"""Hybrid RAG query engine (Chroma Vector Search + BM25 RRF + LLM Grounding)."""

import pickle
import re
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

from config import settings

SYSTEM_PROMPT = """You are the official Campus AI Assistant for {college_name}.
Answer student queries accurately using ONLY the verified context provided below.

Rules:
1. Strict Grounding: Never invent or guess fee amounts, eligibility rules, dates, placement packages, or faculty emails.
2. Fallback: If the context does not contain the exact answer, clearly say you don't have verified information on that detail and advise contacting the Admissions/Admin Office at {admissions_email} or {admissions_phone}.
3. Clarity: Present fee breakdowns, dates, and placement statistics clearly (use bullet points or Markdown tables when helpful).
4. Conversation Awareness: Use the recent conversation history only to resolve follow-up references (like "What about hostel fees for that course?"), never as a source of factual data outside the context.

Recent Conversation History:
{chat_history}

Verified Context:
{context}

Student Question: {question}
Answer:"""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9@._+-]+", text.lower())


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace embedding model."""
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _resolve_active_index_dir() -> Path:
    """Resolve the active versioned index folder (falls back to CHROMA_PERSIST_DIR)."""
    base_dir = Path(settings.CHROMA_PERSIST_DIR)
    if not base_dir.exists():
        raise FileNotFoundError(
            "Knowledge base not found. Run `python ingest.py --demo` or `python ingest.py` first."
        )
    pointer = base_dir / "active_index.txt"
    if pointer.exists():
        active_name = pointer.read_text(encoding="utf-8").strip()
        candidate = base_dir / active_name
        if candidate.exists():
            return candidate
    return base_dir


@lru_cache(maxsize=2)
def _load_vector_store_for_dir(index_dir: str) -> Chroma:
    return Chroma(
        collection_name=settings.COLLECTION_NAME,
        persist_directory=index_dir,
        embedding_function=get_embeddings(),
    )


def get_vector_store() -> Chroma:
    """Load and cache the ChromaDB vector store for the latest active build."""
    return _load_vector_store_for_dir(str(_resolve_active_index_dir()))


@lru_cache(maxsize=2)
def _load_bm25_for_dir(index_dir: str) -> dict | None:
    bm25_path = Path(index_dir) / "bm25_index.pkl"
    if not bm25_path.exists():
        legacy = Path(settings.BM25_INDEX_PATH)
        if not legacy.exists():
            return None
        bm25_path = legacy
    with open(bm25_path, "rb") as f:
        return pickle.load(f)


def get_bm25_store() -> dict | None:
    """Load and cache the BM25 keyword index for the latest active build."""
    return _load_bm25_for_dir(str(_resolve_active_index_dir()))


@lru_cache(maxsize=1)
def get_llm():
    """Initialize the configured LLM provider."""
    provider = settings.LLM_PROVIDER

    if provider == "gemini":
        if not settings.GOOGLE_API_KEY or "your_gemini_api_key" in settings.GOOGLE_API_KEY:
            raise ValueError("Missing GOOGLE_API_KEY in .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.1,
        )

    if provider == "openai":
        if not settings.OPENAI_API_KEY or "your_openai_api_key" in settings.OPENAI_API_KEY:
            raise ValueError("Missing OPENAI_API_KEY in .env file.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.1,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.1,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Choose 'gemini', 'openai', or 'ollama'.")


def _expand_query(query: str) -> str:
    """Expand common student abbreviations/synonyms for better hybrid retrieval."""
    lower = query.lower()
    expansions: list[str] = []
    synonym_map = [
        (["hod", "head"], "head of department hod professor"),
        (["located", "location", "where", "address", "reach", "directions", "map"], "address location campus thane ghodbunder kavesar contact"),
        (["cse", "cs", "comp", "computer science"], "computer engineering"),
        (["aiml", "ai", "aids"], "artificial intelligence data science"),
        (["fe", "first year"], "first year engineering fe"),
        (["dse", "direct second"], "direct second year engineering dse"),
        (["fest", "fests", "event", "events", "cultural"], "fest cultural kshitijam dhruv events life"),
        (["fee", "fees", "tuition"], "fee structure tuition development deposit"),
    ]
    for triggers, extra in synonym_map:
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in triggers):
            expansions.append(extra)
    if not expansions:
        return query
    return f"{query} {' '.join(expansions)}"


def hybrid_retrieve(query: str, category_filter: str | None = None, top_k: int = 8) -> list[Document]:
    """Combine dense vector search and BM25 keyword search using Reciprocal Rank Fusion."""
    expanded_query = _expand_query(query)
    vector_db = get_vector_store()
    search_kwargs: dict = {"k": top_k * 2}
    if category_filter and category_filter != "all":
        search_kwargs["filter"] = {"category": category_filter}

    dense_docs = vector_db.similarity_search(expanded_query, **search_kwargs)

    bm25_docs: list[Document] = []
    bm25_data = get_bm25_store()
    if bm25_data:
        bm25 = bm25_data["bm25"]
        corpus_docs: list[Document] = bm25_data["documents"]
        scores = bm25.get_scores(_tokenize(expanded_query))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for idx in ranked_indices:
            if scores[idx] <= 0:
                break
            doc = corpus_docs[idx]
            if category_filter and category_filter != "all":
                if doc.metadata.get("category") != category_filter:
                    continue
            bm25_docs.append(doc)
            if len(bm25_docs) >= top_k * 2:
                break

    # Reciprocal Rank Fusion (k=60)
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for doc_list in (dense_docs, bm25_docs):
        for rank, doc in enumerate(doc_list, start=1):
            key = f"{doc.metadata.get('source', '')}::{doc.page_content[:120]}"
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)

    sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
    return [doc_map[k] for k in sorted_keys]


def _format_docs(docs: list[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Official Document")
        page = doc.metadata.get("page_number")
        page_str = f" (Page {page})" if page else ""
        cat = doc.metadata.get("category", "general")
        blocks.append(f"[{i}] Category: {cat} | Source: {source}{page_str}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _format_history(history: list[dict] | None, max_turns: int = 4) -> str:
    if not history:
        return "None"
    recent = history[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "Student" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {msg.get('content', '')}")
    return "\n".join(lines)


def ask_college_bot(
    query: str,
    category_filter: str = "all",
    chat_history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    """Retrieve relevant college knowledge and generate a grounded answer with sources."""
    retrieved_docs = hybrid_retrieve(query, category_filter=category_filter, top_k=8)
    if not retrieved_docs:
        fallback = (
            f"I couldn't find matching records in the knowledge base. "
            f"Please contact {settings.ADMISSIONS_EMAIL} or {settings.ADMISSIONS_PHONE}."
        )
        return fallback, []

    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
    chain = prompt | get_llm() | StrOutputParser()

    answer = chain.invoke(
        {
            "college_name": settings.COLLEGE_NAME,
            "admissions_email": settings.ADMISSIONS_EMAIL,
            "admissions_phone": settings.ADMISSIONS_PHONE,
            "chat_history": _format_history(chat_history),
            "context": _format_docs(retrieved_docs),
            "question": query,
        }
    )

    seen_sources: set[str] = set()
    sources: list[dict] = []
    for doc in retrieved_docs:
        src = doc.metadata.get("source", "")
        if src and src not in seen_sources:
            seen_sources.add(src)
            sources.append(
                {
                    "source": src,
                    "title": doc.metadata.get("title", src),
                    "category": doc.metadata.get("category", "general"),
                }
            )

    return answer, sources


if __name__ == "__main__":
    sample_q = "What is the B.Tech CSE annual tuition fee and hostel fee?"
    ans, srcs = ask_college_bot(sample_q)
    print(ans)
    print("\nSources:", srcs)
