"""OrgIQ: PDF ingest, RAG agent, statements and payment-status questions.
This is the old OrgIQ main.py turned into a router plus reusable functions. config.py and services/ are unchanged.
main.py mounts the router at /orgiq and calls load_chunks() and start_live_search() at startup."""
import logging
import os
import re
import shutil
from datetime import date
from urllib.parse import urlencode

import chromadb
import fitz  # PyMuPDF (pip install pymupdf) - needed by extract_text()
import psycopg2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from config import CHROMA_PATH, UPLOAD_DIR, embeddings
from neft.settings import ACCOUNT_ID
from services.query_service import validate_query
from services.statement_service import (
    build_excel, build_pdf, fetch_holder, fetch_statement, is_statement_request,
    resolve_period, validate_range,
)
from services.payment_service import (
    PaymentQueryError, answer_payment_question, is_payment_status_request,
)
from services.agent_service import (
    build_agent, chunk_id, format_sources, get_searcher, invalidate_searcher,
    resolve_live_mode, start_bridge,
)

log = logging.getLogger("orgiq")
router = APIRouter()

# off        = never use the web (MCP server isn't even started)
# auto       = model decides when to search the web
# docs_first = web only if question asks for current data, or documents had nothing relevant
LIVE_SEARCH_MODE = os.getenv("LIVE_SEARCH_MODE", "docs_first").lower()

# collection name -> chunks (BM25 pool) and chunk_id -> metadata (for citations)
chunk_store: dict[str, list] = {}
chunk_lookup: dict[str, dict] = {}


def _index(collection_name: str, docs: list) -> None:
    chunk_store[collection_name] = docs
    for d in docs:
        chunk_lookup[chunk_id(d)] = d.metadata


# ── Startup / shutdown pieces, called from main.py ────────────
def load_chunks() -> None:
    """Reload chunks from Chroma so the BM25 index works after a restart."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        for col in client.list_collections():
            res = client.get_collection(col.name).get()
            docs = [Document(page_content=t, metadata=m or {})
                    for t, m in zip(res["documents"], res["metadatas"])]
            _index(col.name, docs)
            print(f"✅ Loaded '{col.name}' → {len(docs)} chunks")
    except Exception as e:
        print(f"⚠️  Startup load failed: {e}")


def start_live_search():
    """Starts the MCP live-search server once (None if off or unavailable)."""
    bridge = start_bridge() if LIVE_SEARCH_MODE != "off" else None
    print("✅ MCP live search:", "on" if bridge else "off")
    return bridge


class AskRequest(BaseModel):
    question: str
    pdf_name: str = "default"
    live_search: bool | None = None   # None = server default; false = documents only; true = allow web


class StatementRequest(BaseModel):
    question: str                      # e.g. "statement of last 3 months"
    fmt: str = "xlsx"                  # "xlsx" or "pdf"


# ── Ingest helpers (unchanged) ────────────────────────────────
def extract_text(pdf_path: str) -> str:
    return "".join(page.get_text() for page in fitz.open(pdf_path))


def clean_text(text: str) -> str:
    text = re.sub(r'Page\s+\d+\s+of\s+\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def split_by_headings(text: str) -> list:
    parts = re.split(r'\n([A-Z][A-Z\s\&\-]{3,})\n', text)
    if len(parts) == 1:
        return [{"heading": "GENERAL", "content": text.strip()}]
    sections = []
    if parts[0].strip():
        sections.append({"heading": "INTRODUCTION", "content": parts[0].strip()})
    for i in range(1, len(parts) - 1, 2):
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if content:
            sections.append({"heading": parts[i].strip(), "content": content})
    return sections


def chunk_sections(sections: list, source: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100, separators=["\n\n", "\n", ".", " "])
    out = []
    for s in sections:
        out.extend(splitter.create_documents(
            texts=[s["content"]],
            metadatas=[{"source": source, "section": s["heading"], "type": "hybrid"}]))
    return out


def get_collection_name(pdf_name: str) -> str:
    return pdf_name.replace(".pdf", "").replace(" ", "_").lower()


# ── Reusable functions (used by the routes below and by chat_routes.py) ──
def list_documents() -> dict:
    return {"pdfs": list(chunk_store), "total": len(chunk_store)}


def ingest_file(filename: str, fileobj) -> dict:
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")
    pdf_path = os.path.join(UPLOAD_DIR, os.path.basename(filename))
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(fileobj, f)
    try:
        sections = split_by_headings(clean_text(extract_text(pdf_path)))
        chunks = chunk_sections(sections, source=filename)
        name = get_collection_name(filename)

        # Re-ingest must not stack duplicate vectors in the collection
        try:
            chromadb.PersistentClient(path=CHROMA_PATH).delete_collection(name)
        except Exception:
            pass
        Chroma.from_documents(documents=chunks, embedding=embeddings,
                              persist_directory=CHROMA_PATH, collection_name=name)
        _index(name, chunks)
        invalidate_searcher(name)  # BM25 index must be rebuilt
        return {"message": f"'{filename}' ingested successfully",
                "total_chunks": len(chunks), "sections_found": len(sections),
                "pdf_name": filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def run_ask(question: str, pdf_name: str, live_search: bool | None, bridge) -> dict:
    """Statement request -> download link. Payment-status question -> LLM -> SQL -> DB -> LLM polish.
    Anything else -> RAG agent over the chosen document. The account is always ACCOUNT_ID, never client input.
    Plain function (not async) on purpose: the agent loop blocks, so call it from a plain `def` route."""
    question = validate_query(question)

    if is_statement_request(question):
        start, end = resolve_period(question)
        return {
            "answer": f"Your account statement for {start:%d %b %Y} to {end:%d %b %Y} is ready to download.",
            "sources": [], "status": "statement", "live_mode": "off",
            "tools_used": ["statement"], "run_id": None,
            "download_url": "/orgiq/statement/download?" + urlencode({"start": start, "end": end}),
        }

    if is_payment_status_request(question):
        try:
            r = answer_payment_question(question, ACCOUNT_ID)
        except PaymentQueryError as e:
            return {"answer": str(e), "sources": [], "status": "payment_rejected",
                    "live_mode": "off", "tools_used": ["payment_status"], "run_id": None}
        except psycopg2.Error:
            log.exception("payment query failed")
            raise HTTPException(status_code=503, detail="Payment lookup is temporarily unavailable.")
        return {"answer": r["answer"], "sources": [], "status": "payment_status",
                "live_mode": "off", "tools_used": ["payment_status"], "run_id": None}

    name = get_collection_name(pdf_name)
    if name not in chunk_store:
        raise HTTPException(status_code=404,
                            detail=f"'{pdf_name}' not found. Please ingest it first via POST /ingest")

    mode = resolve_live_mode(LIVE_SEARCH_MODE, live_search)
    agent = build_agent(get_searcher(name, chunk_store[name]), bridge=bridge,
                        live_mode=mode, question=question)
    r = agent.run(question)
    return {
        "answer": r.answer,
        "sources": format_sources(r, chunk_lookup),
        "status": r.status,          # success | blocked | guardrail_failed | max_steps | ...
        "live_mode": mode,
        "tools_used": r.tools_used,  # shows whether live web search was used
        "run_id": r.run_id,          # look this up in traces/runs.jsonl
    }


def _statement_file(start: date, end: date, fmt: str = "xlsx") -> StreamingResponse:
    fmt = (fmt or "xlsx").lower()
    if fmt not in ("xlsx", "pdf"):
        raise HTTPException(status_code=422, detail="fmt must be 'xlsx' or 'pdf'.")

    df = fetch_statement(start, end, ACCOUNT_ID)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No transactions between {start} and {end}.")

    if fmt == "pdf":
        data = build_pdf(df, start, end, fetch_holder(ACCOUNT_ID))
        media = "application/pdf"
    else:
        data = build_excel(df)
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    filename = f"statement_{start}_{end}.{fmt}"
    return StreamingResponse(
        iter([data]),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                 "X-Statement-Period": f"{start} to {end}",
                 "Access-Control-Expose-Headers": "Content-Disposition, X-Statement-Period"},
    )


# ── Routes (mounted under /orgiq; the combined UI uses /api/chat instead) ──
@router.post("/ingest")
def ingest(file: UploadFile = File(...)):
    return ingest_file(file.filename or "", file.file)


@router.post("/ask")
def ask(body: AskRequest, request: Request):
    return run_ask(body.question, body.pdf_name, body.live_search, request.app.state.bridge)


@router.post("/statement")
def statement(body: StatementRequest):
    """Prompt -> date range -> parameterized SQL -> Excel or PDF download."""
    question = validate_query(body.question)
    start, end = resolve_period(question)
    return _statement_file(start, end, body.fmt)


@router.get("/statement/download")
def statement_download(start: date, end: date, fmt: str = "xlsx"):
    """Target of the download_url returned by /ask and /api/chat. Add &fmt=pdf for the PDF."""
    start, end = validate_range(start, end)
    return _statement_file(start, end, fmt)


@router.get("/pdfs")
def list_pdfs():
    return list_documents()
