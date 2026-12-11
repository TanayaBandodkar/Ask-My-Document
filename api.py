import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

import chromadb
import fitz  # PyMuPDF
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_chroma import Chroma
from pydantic import BaseModel

from src.ingest import chunk_pages, load_pdfs
from src.rag_pipeline import answer_question, compare_papers

app = FastAPI(title="Smart Research RAG API", version="2.0.0")

MAX_UPLOAD_PDFS = 5
BASE_UPLOAD_ROOT = Path("data/sessions")
BASE_CHROMA_ROOT = Path("chroma_sessions")
STATIC_DIR = Path("static")

BASE_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
BASE_CHROMA_ROOT.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "been", "have", "has", "had", "into", "onto", "over", "under", "between",
    "using", "used", "based", "each", "both", "such", "than", "then", "also",
    "not", "but", "can", "may", "will", "would", "could", "should", "which",
    "what", "when", "where", "who", "whom", "whose", "why", "how", "all", "any",
    "some", "more", "most", "other", "only", "very", "just", "per", "page",
}


class AskRequest(BaseModel):
    query: str
    top_k: int = 6


class CompareRequest(BaseModel):
    query: str
    papers: Optional[list[str]] = None
    per_paper_k: int = 3
    pool_k: int = 20


def _resolve_session_id(x_session_id: Optional[str]) -> str:
    if x_session_id and re.fullmatch(r"[A-Za-z0-9_-]{4,32}", x_session_id):
        return x_session_id
    return uuid.uuid4().hex[:10]


def _session_paths(session_id: str) -> tuple[Path, str, str]:
    upload_dir = BASE_UPLOAD_ROOT / session_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = str(BASE_CHROMA_ROOT / session_id)
    collection_name = f"uploaded_docs_{session_id}"
    return upload_dir, chroma_dir, collection_name


def _get_embedding_fn():
    from langchain_huggingface import HuggingFaceEmbeddings
    import src.retriever as r_mod

    if hasattr(r_mod, "get_embeddings"):
        return r_mod.get_embeddings()

    model_name = getattr(r_mod, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def _reset_collection(chroma_dir: str, collection_name: str) -> None:
    if not Path(chroma_dir).exists():
        return
    try:
        client = chromadb.PersistentClient(path=chroma_dir)
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(name=collection_name)
    except Exception:
        shutil.rmtree(chroma_dir, ignore_errors=True)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in STOPWORDS}


def _select_answer_sentences(snippets: list[str], answer_text: str, query_text: str) -> list[str]:
    ref_tokens = _content_tokens(f"{answer_text} {query_text}")
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()

    for snippet in snippets:
        if not snippet:
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n+", snippet):
            cleaned = _normalize_ws(sent)
            if len(cleaned) < 20 or cleaned in seen:
                continue
            seen.add(cleaned)
            overlap = len(_content_tokens(cleaned) & ref_tokens)
            scored.append((overlap, cleaned))

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [s for score, s in scored if score >= 2][:4]
    return selected if selected else [s for _, s in scored[:2]]


def _render_highlighted_page(
    pdf_path: Path,
    page_num: int,
    snippets: list[str],
    answer_text: str = "",
    query_text: str = "",
) -> tuple[bytes, int, int]:
    doc = fitz.open(str(pdf_path))
    total_pages = max(1, len(doc))
    safe_page = max(1, min(page_num, total_pages))
    page = doc[safe_page - 1]

    targets = _select_answer_sentences(snippets, answer_text, query_text)
    highlights = 0

    for sent in targets:
        candidates = [sent]
        if len(sent) > 95:
            candidates.append(sent[:95].rsplit(" ", 1)[0])
        if len(sent) > 55:
            candidates.append(sent[:55].rsplit(" ", 1)[0])

        matched = False
        for cand in candidates:
            cand = cand.strip()
            if len(cand) < 25:
                continue
            rects = page.search_for(cand)
            if rects:
                for r in rects[:4]:
                    annot = page.add_highlight_annot(r)
                    annot.set_colors(stroke=(1.0, 0.88, 0.1))
                    annot.set_opacity(0.55)
                    annot.update()
                    highlights += 1
                matched = True
                break

        if not matched:
            long_terms = sorted(
                [w for w in re.findall(r"[A-Za-z0-9._-]{8,}", sent) if w.lower() not in STOPWORDS],
                key=len,
                reverse=True,
            )
            for term in long_terms[:2]:
                for r in page.search_for(term)[:2]:
                    annot = page.add_highlight_annot(r)
                    annot.set_colors(stroke=(1.0, 0.88, 0.1))
                    annot.set_opacity(0.45)
                    annot.update()
                    highlights += 1

    pix = page.get_pixmap(matrix=fitz.Matrix(1.75, 1.75))
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes, total_pages, highlights


@app.get("/")
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_file)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/session/new")
def create_session():
    sid = uuid.uuid4().hex[:10]
    _session_paths(sid)
    return {"session_id": sid}


@app.delete("/session")
def reset_session(x_session_id: Optional[str] = Header(default=None)):
    sid = _resolve_session_id(x_session_id)
    upload_dir, chroma_dir, _ = _session_paths(sid)
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    if Path(chroma_dir).exists():
        shutil.rmtree(chroma_dir, ignore_errors=True)
    return {"session_id": sid, "files": [], "page_counts": {}}


@app.post("/upload")
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    x_session_id: Optional[str] = Header(default=None),
):
    sid = _resolve_session_id(x_session_id)
    upload_dir, chroma_dir, collection_name = _session_paths(sid)

    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF.")

    selected = files[:MAX_UPLOAD_PDFS]
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    _reset_collection(chroma_dir, collection_name)

    saved_files: list[str] = []
    page_counts: dict[str, int] = {}

    for uf in selected:
        safe_name = Path(uf.filename or "document.pdf").name
        if not safe_name.lower().endswith(".pdf"):
            continue
        dest = upload_dir / safe_name
        content = await uf.read()
        dest.write_bytes(content)
        saved_files.append(safe_name)
        with fitz.open(str(dest)) as doc:
            page_counts[safe_name] = max(1, len(doc))

    if not saved_files:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pages = load_pdfs(str(upload_dir))
    if not pages:
        raise HTTPException(status_code=400, detail="No extractable text found in uploaded PDF(s).")

    chunks = chunk_pages(pages, chunk_size=700, chunk_overlap=120)
    if not chunks:
        raise HTTPException(status_code=400, detail="Failed to chunk uploaded PDF(s).")

    emb = _get_embedding_fn()
    client = chromadb.PersistentClient(path=chroma_dir)
    Chroma.from_texts(
        texts=[c["text"] for c in chunks],
        embedding=emb,
        metadatas=[
            {"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]}
            for c in chunks
        ],
        ids=[c["chunk_id"] for c in chunks],
        client=client,
        collection_name=collection_name,
    )

    return {
        "session_id": sid,
        "files": saved_files,
        "page_counts": page_counts,
        "chunks_indexed": len(chunks),
        "capped_at": MAX_UPLOAD_PDFS if len(files) > MAX_UPLOAD_PDFS else None,
    }


@app.post("/ask")
def ask_endpoint(
    payload: AskRequest,
    x_session_id: Optional[str] = Header(default=None),
):
    sid = _resolve_session_id(x_session_id)
    _, chroma_dir, collection_name = _session_paths(sid)
    if not Path(chroma_dir).exists():
        raise HTTPException(status_code=400, detail="No indexed PDFs found for this session.")

    result = answer_question(
        payload.query.strip(),
        k=payload.top_k,
        persist_dir=chroma_dir,
        collection_name=collection_name,
    )
    return {"session_id": sid, **result}


@app.post("/compare")
def compare_endpoint(
    payload: CompareRequest,
    x_session_id: Optional[str] = Header(default=None),
):
    sid = _resolve_session_id(x_session_id)
    _, chroma_dir, collection_name = _session_paths(sid)
    if not Path(chroma_dir).exists():
        raise HTTPException(status_code=400, detail="No indexed PDFs found for this session.")

    result = compare_papers(
        payload.query.strip(),
        papers=payload.papers,
        per_paper_k=payload.per_paper_k,
        pool_k=payload.pool_k,
        persist_dir=chroma_dir,
        collection_name=collection_name,
    )
    return {"session_id": sid, **result}


@app.post("/page-image")
def page_image_endpoint(
    file: str = Form(...),
    page: int = Form(1),
    answer_text: str = Form(""),
    query_text: str = Form(""),
    snippets_json: str = Form("[]"),
    x_session_id: Optional[str] = Header(default=None),
):
    import json

    sid = _resolve_session_id(x_session_id)
    upload_dir, _, _ = _session_paths(sid)
    pdf_path = upload_dir / Path(file).name
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not found in session.")

    try:
        snippets = json.loads(snippets_json)
        if not isinstance(snippets, list):
            snippets = []
    except Exception:
        snippets = []

    img_bytes, total_pages, hits = _render_highlighted_page(
        pdf_path=pdf_path,
        page_num=page,
        snippets=snippets,
        answer_text=answer_text,
        query_text=query_text,
    )
    return Response(
        content=img_bytes,
        media_type="image/png",
        headers={
            "X-Total-Pages": str(total_pages),
            "X-Highlights": str(hits),
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)