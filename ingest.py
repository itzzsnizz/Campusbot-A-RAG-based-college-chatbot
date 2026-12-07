"""Knowledge base builder for the College RAG Chatbot.

Supports two modes:
  - Demo mode (`python ingest.py --demo`): Indexes ONLY local sample docs in data/raw_docs/
    so you can test without configuring a real college website.
  - Live mode (`python ingest.py`): Crawls the official college website & PDFs configured
    in sources.json, plus local PDFs in data/pdfs/ (never mixes in demo docs).
"""

import argparse
import base64
import io
import json
import os
import pickle
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pdfplumber
import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from markdownify import markdownify as md
from rank_bm25 import BM25Okapi

from config import settings

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

CATEGORY_RULES = [
    ("fee", ["fee", "tuition", "hostel-fee", "scholarship", "payment", "refund"]),
    ("placement", ["placement", "recruit", "career", "package", "internship", "alumni", "training-placement"]),
    ("faculty", ["faculty", "professor", "staff", "hod", "directory", "computer", "mechanical", "civil", "mechatronics", "artificial-intelligence", "humanities", "academics"]),
    ("event", ["event", "fest", "club", "cultural", "techfest", "hackathon", "sports", "life-at", "newsletter", "kshitijam"]),
    ("admission", ["admission", "apply", "eligibility", "cutoff", "seat", "counseling", "intake", "brochure"]),
]


def infer_category(text_hint: str, default: str = "general") -> str:
    """Infer a standardized category tag from a URL, filename, or title."""
    lower = text_hint.lower()
    for category, keywords in CATEGORY_RULES:
        if any(kw in lower for kw in keywords):
            return category
    return default


def tokenize_for_bm25(text: str) -> list[str]:
    """Simple alphanumeric tokenizer used consistently for BM25 indexing and querying."""
    return re.findall(r"[a-z0-9@._+-]+", text.lower())


def normalize_url(url: str, preferred_scheme: str = "https") -> str:
    """Normalize URL fragments and scheme to prevent duplicate crawls."""
    clean = url.split("#")[0].strip()
    parsed = urlparse(clean)
    if parsed.scheme in ("http", "https") and preferred_scheme == "https":
        clean = parsed._replace(scheme="https").geturl()
    return clean


def clean_html_to_document(url: str, html: str) -> tuple[Document | None, list[str], list[str]]:
    """Extract clean Markdown text, internal links, and PDF links from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")

    internal_links: list[str] = []
    pdf_links: list[str] = []
    parsed_base = urlparse(url)
    base_domain = parsed_base.netloc

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        abs_url = normalize_url(urljoin(url, href), preferred_scheme=parsed_base.scheme)
        parsed = urlparse(abs_url)
        if parsed.netloc != base_domain:
            continue
        if abs_url.lower().endswith(".pdf"):
            pdf_links.append(abs_url)
        else:
            internal_links.append(abs_url)

    # Strip boilerplate, scripts, Elementor header/footer, and inline images/SVGs
    for tag in soup.find_all(attrs={"data-elementor-type": re.compile(r"header|footer", re.I)}):
        tag.decompose()
    for tag in soup(["nav", "header", "footer", "script", "style", "aside", "form", "noscript", "img", "svg"]):
        tag.decompose()

    main_container = (
        soup.find(attrs={"data-elementor-type": "wp-page"})
        or soup.find("main")
        or soup.find("div", {"id": re.compile(r"^(content|main|primary|main-content)$", re.I)})
        or soup.body
        or soup
    )

    markdown_text = md(str(main_container), heading_style="ATX")
    cleaned_text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown_text)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()
    if len(cleaned_text) < 80:
        return None, internal_links, pdf_links

    title = soup.title.string.strip() if soup.title and soup.title.string else url
    doc = Document(
        page_content=f"# {title}\n\n{cleaned_text}",
        metadata={
            "source": url,
            "title": title,
            "category": infer_category(f"{url} {title}"),
            "content_type": "webpage",
        },
    )
    return doc, internal_links, pdf_links


def _parse_sitemap_xml(xml_bytes: bytes, visited_sitemaps: set[str]) -> list[str]:
    """Recursively parse <urlset> or <sitemapindex> XML files."""
    urls: list[str] = []
    root = ET.fromstring(xml_bytes)
    tag_name = root.tag.lower()

    if tag_name.endswith("sitemapindex"):
        for loc in root.iter():
            if loc.tag.lower().endswith("loc") and loc.text:
                sub_url = loc.text.strip()
                if sub_url not in visited_sitemaps:
                    visited_sitemaps.add(sub_url)
                    try:
                        sub_resp = requests.get(sub_url, headers=REQUEST_HEADERS, timeout=10)
                        if sub_resp.status_code == 200:
                            urls.extend(_parse_sitemap_xml(sub_resp.content, visited_sitemaps))
                    except Exception:
                        pass
    elif tag_name.endswith("urlset"):
        for loc in root.iter():
            if loc.tag.lower().endswith("loc") and loc.text:
                urls.append(loc.text.strip())
    return urls


def fetch_sitemap_urls(base_url: str) -> list[str]:
    """Discover URLs from sitemap.xml or wp-sitemap.xml if present."""
    for candidate in ("sitemap.xml", "wp-sitemap.xml"):
        sitemap_url = urljoin(base_url.rstrip("/") + "/", candidate)
        try:
            resp = requests.get(sitemap_url, headers=REQUEST_HEADERS, timeout=10)
            if resp.status_code == 200 and ("<urlset" in resp.text or "<sitemapindex" in resp.text):
                urls = _parse_sitemap_xml(resp.content, {sitemap_url})
                if urls:
                    return urls
        except Exception as exc:
            print(f"  [Info] Sitemap check skipped ({sitemap_url}): {exc}")
    return []


def should_visit_url(url: str, base_domain: str, include_kw: list[str], exclude_kw: list[str]) -> bool:
    """Filter URLs to keep crawling focused on relevant college pages."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.netloc != base_domain:
        return False
    lower_url = url.lower()
    if any(bad in lower_url for bad in exclude_kw):
        return False
    if lower_url.endswith((".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4", ".css", ".js")):
        return False
    if include_kw:
        return any(kw in lower_url for kw in include_kw)
    return True


def format_table_as_markdown(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table grid into a clean Markdown table."""
    cleaned_rows = [
        [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
        for row in table
        if any(cell and cell.strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded_rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in padded_rows[1:])
    return f"{header}\n{separator}\n{body}" if body else f"{header}\n{separator}"


def _ocr_pdf_page_with_gemini(file_path: str, page_index_zero_based: int) -> str:
    """Extract text & tables from a scanned PDF page using Gemini Vision when available."""
    if not settings.GOOGLE_API_KEY or "your_gemini_api_key" in settings.GOOGLE_API_KEY:
        return ""
    try:
        import pypdfium2 as pdfium
        from langchain_core.messages import HumanMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        pdf_doc = pdfium.PdfDocument(file_path)
        page = pdf_doc[page_index_zero_based]
        bitmap = page.render(scale=2.0)
        pil_image = bitmap.to_pil()

        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

        llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,
        )
        msg = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Extract all text, headings, numbers, fee amounts, dates, and tables "
                        "from this college document page accurately as clean Markdown. "
                        "Format tables as Markdown tables. Do not add commentary."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                },
            ]
        )
        response = llm.invoke([msg])
        return str(response.content).strip()
    except Exception as exc:
        print(f"  [Warn] Scanned PDF OCR fallback failed on page {page_index_zero_based + 1}: {exc}")
        return ""


def extract_pdf_documents(
    pdf_source: str,
    category: str | None = None,
    max_pages: int | None = None,
) -> list[Document]:
    """Extract text and Markdown tables from a local or remote PDF (with OCR fallback)."""
    docs: list[Document] = []
    temp_path: str | None = None
    file_path = pdf_source

    if pdf_source.startswith(("http://", "https://")):
        resp = requests.get(pdf_source, headers=REQUEST_HEADERS, timeout=25)
        resp.raise_for_status()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(resp.content)
            temp_path = tmp.name
        file_path = temp_path

    inferred_cat = category or infer_category(pdf_source, default="admission")
    title = Path(urlparse(pdf_source).path).name or "College Document"

    try:
        with pdfplumber.open(file_path) as pdf:
            total_pages = len(pdf.pages)
            if max_pages is not None and total_pages > max_pages:
                print(f"  [Skip Large PDF] {title} has {total_pages} pages (limit={max_pages})", flush=True)
                return []
            for idx, page in enumerate(pdf.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                tables = page.extract_tables() or []
                table_blocks = [format_table_as_markdown(t) for t in tables]
                table_md = "\n\n".join(tb for tb in table_blocks if tb)

                combined = "\n\n".join(part for part in [page_text, table_md] if part).strip()

                # Fallback for short scanned-image PDFs (e.g. fee structure circulars <= 6 pages)
                if len(combined) < 30 and len(page.images) > 0 and total_pages <= 6:
                    print(f"  [OCR] Page {idx}/{total_pages} of {title} appears scanned; extracting via Gemini Vision...", flush=True)
                    combined = _ocr_pdf_page_with_gemini(file_path, idx - 1)

                if combined:
                    docs.append(
                        Document(
                            page_content=f"# {title} (Page {idx})\n\n{combined}",
                            metadata={
                                "source": pdf_source,
                                "title": title,
                                "page_number": idx,
                                "category": inferred_cat,
                                "content_type": "pdf",
                            },
                        )
                    )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    return docs


def load_local_pdfs() -> list[Document]:
    """Load official college PDFs placed in data/pdfs/."""
    docs: list[Document] = []
    if settings.LOCAL_PDF_DIR.exists():
        for pdf_path in sorted(settings.LOCAL_PDF_DIR.glob("*.pdf")):
            try:
                pdf_docs = extract_pdf_documents(str(pdf_path))
                for d in pdf_docs:
                    d.metadata["source"] = f"local_pdf:{pdf_path.name}"
                docs.extend(pdf_docs)
                print(f"  [Local PDF] {pdf_path.name} -> {len(pdf_docs)} pages")
            except Exception as exc:
                print(f"  [Warn] Could not parse local PDF {pdf_path.name}: {exc}")
    return docs


def load_demo_docs() -> list[Document]:
    """Load sample demo Markdown/text files from data/demo_docs/ (used ONLY in --demo mode)."""
    docs: list[Document] = []
    if settings.DEMO_DOCS_DIR.exists():
        for file_path in sorted(settings.DEMO_DOCS_DIR.glob("*")):
            if file_path.suffix.lower() in (".md", ".txt"):
                content = file_path.read_text(encoding="utf-8").strip()
                if content:
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": f"demo:{file_path.name}",
                                "title": file_path.stem.replace("_", " ").title(),
                                "category": infer_category(file_path.name),
                                "content_type": "demo_doc",
                            },
                        )
                    )
    return docs


def load_custom_docs() -> list[Document]:
    """Load user-authored .md/.txt files from data/custom_docs/ in live mode."""
    docs: list[Document] = []
    if settings.CUSTOM_DOCS_DIR.exists():
        for file_path in sorted(settings.CUSTOM_DOCS_DIR.glob("*")):
            if file_path.suffix.lower() in (".md", ".txt"):
                content = file_path.read_text(encoding="utf-8").strip()
                if content:
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": f"custom:{file_path.name}",
                                "title": file_path.stem.replace("_", " ").title(),
                                "category": infer_category(file_path.name),
                                "content_type": "custom_doc",
                            },
                        )
                    )
    return docs


def export_raw_docs(raw_docs: list[Document]) -> None:
    """Save extracted webpages and PDFs as readable Markdown files in data/raw_docs/."""
    out_dir = settings.RAW_DOCS_DIR
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[Document]] = {}
    for doc in raw_docs:
        src = str(doc.metadata.get("source", "unknown"))
        grouped.setdefault(src, []).append(doc)

    for idx, (src, docs) in enumerate(grouped.items(), start=1):
        ctype = docs[0].metadata.get("content_type", "doc")
        slug_base = urlparse(src).path.strip("/") if src.startswith("http") else src.split(":", 1)[-1]
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", slug_base).strip("_")[:60] or f"doc_{idx}"
        filename = f"{idx:02d}_{ctype}_{slug}.md"
        meta_header = (
            f"<!-- source: {src} | category: {docs[0].metadata.get('category', 'general')} -->\n\n"
        )
        body = "\n\n---\n\n".join(d.page_content for d in docs)
        (out_dir / filename).write_text(meta_header + body, encoding="utf-8")

    print(f"--- Exported {len(grouped)} raw source files to: {out_dir} ---", flush=True)


def crawl_website_from_config() -> list[Document]:
    """Crawl college webpages and PDFs defined in sources.json."""
    if not settings.SOURCES_CONFIG_PATH.exists():
        print("[Warn] sources.json not found. Skipping website crawl.")
        return []

    cfg = json.loads(settings.SOURCES_CONFIG_PATH.read_text(encoding="utf-8"))
    base_url = cfg.get("base_url", "").strip()
    parsed_base = urlparse(base_url)
    base_domain = parsed_base.netloc
    preferred_scheme = parsed_base.scheme or "https"
    max_pages = int(cfg.get("max_pages_to_crawl", 40))
    delay = float(cfg.get("crawl_delay_seconds", 0.4))
    include_kw = [k.lower() for k in cfg.get("include_url_keywords", [])]
    exclude_kw = [k.lower() for k in cfg.get("exclude_url_keywords", [])]
    exclude_pdf_kw = [k.lower() for k in cfg.get("exclude_pdf_keywords", [])]

    queue: deque[str] = deque(
        normalize_url(u, preferred_scheme) for u in cfg.get("seed_urls", [])
    )
    if cfg.get("use_sitemap") and base_url:
        for sm_url in fetch_sitemap_urls(base_url):
            norm_sm = normalize_url(sm_url, preferred_scheme)
            if should_visit_url(norm_sm, base_domain, include_kw, exclude_kw):
                queue.append(norm_sm)

    visited: set[str] = set()
    discovered_pdfs: dict[str, str] = {}
    for entry in cfg.get("pdf_urls", []):
        if isinstance(entry, dict) and entry.get("url"):
            discovered_pdfs[normalize_url(entry["url"], preferred_scheme)] = entry.get("category", "general")
        elif isinstance(entry, str):
            norm = normalize_url(entry, preferred_scheme)
            discovered_pdfs[norm] = infer_category(norm)

    # Avoid downloading remote PDFs that were already supplied locally in data/pdfs/
    local_pdf_names = {
        p.name.lower() for p in settings.LOCAL_PDF_DIR.glob("*.pdf")
    } if settings.LOCAL_PDF_DIR.exists() else set()

    raw_docs: list[Document] = []

    print(f"--- Crawling up to {max_pages} pages from {base_domain} ---")
    while queue and len(visited) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        try:
            resp = requests.get(url, headers=REQUEST_HEADERS, timeout=15)
            resp.raise_for_status()
            if "text/html" not in resp.headers.get("Content-Type", ""):
                continue

            doc, links, pdfs = clean_html_to_document(url, resp.text)
            if doc:
                raw_docs.append(doc)
                print(f"  [Page {len(raw_docs)}] {url} ({doc.metadata['category']})")

            for pdf_link in pdfs:
                lower_pdf = pdf_link.lower()
                if any(bad in lower_pdf for bad in exclude_pdf_kw):
                    continue
                discovered_pdfs.setdefault(pdf_link, infer_category(pdf_link))

            for link in links:
                if link not in visited and should_visit_url(link, base_domain, include_kw, exclude_kw):
                    queue.append(link)

            time.sleep(delay)
        except Exception as exc:
            print(f"  [Skip] {url}: {exc}")

    if discovered_pdfs:
        print(f"--- Parsing {len(discovered_pdfs)} Official PDFs ---", flush=True)
        explicit_pdf_urls = {
            normalize_url(e["url"], preferred_scheme)
            for e in cfg.get("pdf_urls", [])
            if isinstance(e, dict) and e.get("url")
        }
        to_fetch: list[tuple[str, str, int | None]] = []
        for pdf_url, cat in discovered_pdfs.items():
            pdf_name = Path(urlparse(pdf_url).path).name.lower()
            if pdf_name in local_pdf_names:
                print(f"  [Skip Remote PDF - already in data/pdfs/] {pdf_name}", flush=True)
                continue
            page_cap = None if pdf_url in explicit_pdf_urls else 30
            to_fetch.append((pdf_url, cat, page_cap))

        def _fetch_one(item: tuple[str, str, int | None]) -> tuple[str, list[Document], str | None]:
            u, c, cap = item
            try:
                return u, extract_pdf_documents(u, category=c, max_pages=cap), None
            except Exception as exc:
                return u, [], str(exc)

        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(_fetch_one, item) for item in to_fetch]
            for fut in as_completed(futures):
                pdf_url, pdf_docs, err = fut.result()
                if err:
                    print(f"  [Skip PDF] {pdf_url}: {err}", flush=True)
                elif pdf_docs:
                    raw_docs.extend(pdf_docs)
                    print(f"  [PDF] {pdf_url} -> {len(pdf_docs)} pages", flush=True)

    return raw_docs


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents cleanly and prepend page/source context to every chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1100,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        title = chunk.metadata.get("title", "College Info")
        category = chunk.metadata.get("category", "general")
        header = f"[Page: {title} | Category: {category}]\n"
        if not chunk.page_content.startswith("[Page:"):
            chunk.page_content = header + chunk.page_content
    return chunks


def build_knowledge_base(demo_mode: bool = False) -> None:
    """Ingest documents, build ChromaDB vector index, and persist BM25 index."""
    raw_docs: list[Document] = []

    if demo_mode:
        print("=== Running in DEMO mode (loading sample docs in data/demo_docs/ only) ===", flush=True)
        raw_docs.extend(load_demo_docs())
    else:
        print("=== Running in LIVE mode (crawling sources.json + local data/pdfs/ & data/custom_docs/) ===", flush=True)
        raw_docs.extend(crawl_website_from_config())
        raw_docs.extend(load_local_pdfs())
        raw_docs.extend(load_custom_docs())
        if raw_docs:
            export_raw_docs(raw_docs)

    if not raw_docs:
        raise RuntimeError(
            "No documents were loaded! Check sources.json or add PDFs to data/pdfs/."
        )

    chunks = chunk_documents(raw_docs)
    print(f"--- Indexed {len(raw_docs)} source documents into {len(chunks)} chunks ---", flush=True)

    base_db_dir = Path(settings.CHROMA_PERSIST_DIR)
    base_db_dir.mkdir(parents=True, exist_ok=True)

    # Write into a fresh versioned folder so an open Streamlit process never causes WinError 32 locks
    build_dir = base_db_dir / f"index_{int(time.time())}"
    build_dir.mkdir(parents=True, exist_ok=True)

    print(f"--- Loading embedding model: {settings.EMBEDDING_MODEL} ---", flush=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.COLLECTION_NAME,
        persist_directory=str(build_dir),
    )

    tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(build_dir / "bm25_index.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "documents": chunks}, f)

    (base_db_dir / "active_index.txt").write_text(build_dir.name, encoding="utf-8")

    # Best-effort cleanup of older unused build folders
    for child in base_db_dir.iterdir():
        if child != build_dir and child.name != "active_index.txt":
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except Exception:
                pass

    print(f"Knowledge base built successfully at: {build_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build College RAG Knowledge Base")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build index from local sample data in data/raw_docs/ only.",
    )
    args = parser.parse_args()
    build_knowledge_base(demo_mode=args.demo)
