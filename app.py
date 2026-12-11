import re
import shutil
import uuid
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
import streamlit as st
from langchain_chroma import Chroma

from src.ingest import chunk_pages, load_pdfs
from src.rag_pipeline import answer_question, compare_papers

st.set_page_config(page_title="PDF Grounded Q&A & Comparison", layout="wide")
st.title("Grounded PDF Q&A & Comparison with Visual Highlighting")

MAX_UPLOAD_PDFS = 5
BASE_UPLOAD_ROOT = Path("data/sessions")
BASE_CHROMA_ROOT = Path("chroma_sessions")

# Create a unique session ID per browser session so users/tabs don't collide
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:10]

SESSION_ID = st.session_state.session_id
UPLOAD_DIR = BASE_UPLOAD_ROOT / SESSION_ID
CHROMA_TEST_DIR = str(BASE_CHROMA_ROOT / SESSION_ID)
TEST_COLLECTION = f"uploaded_docs_{SESSION_ID}"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "been", "have", "has", "had", "into", "onto", "over", "under", "between",
    "using", "used", "based", "each", "both", "such", "than", "then", "also",
    "not", "but", "can", "may", "will", "would", "could", "should", "which",
    "what", "when", "where", "who", "whom", "whose", "why", "how", "all", "any",
    "some", "more", "most", "other", "only", "very", "just", "per", "page",
}


def get_uploaded_pdfs() -> list[str]:
    return sorted(p.name for p in UPLOAD_DIR.glob("*.pdf"))[:MAX_UPLOAD_PDFS]


def _get_embedding_fn():
    from langchain_huggingface import HuggingFaceEmbeddings
    import src.retriever as r_mod

    if hasattr(r_mod, "get_embeddings"):
        return r_mod.get_embeddings()

    model_name = getattr(r_mod, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def _reset_test_collection() -> None:
    """Safely drop this session's test collection via Chroma API."""
    if not Path(CHROMA_TEST_DIR).exists():
        return
    try:
        client = chromadb.PersistentClient(path=CHROMA_TEST_DIR)
        existing = [c.name for c in client.list_collections()]
        if TEST_COLLECTION in existing:
            client.delete_collection(name=TEST_COLLECTION)
    except Exception:
        shutil.rmtree(CHROMA_TEST_DIR, ignore_errors=True)


def clear_session_data(start_new_session: bool = False) -> None:
    """Delete only the current session's uploaded files and Chroma store."""
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    if Path(CHROMA_TEST_DIR).exists():
        shutil.rmtree(CHROMA_TEST_DIR, ignore_errors=True)

    st.session_state.rag_result = None
    st.session_state.last_query = ""
    st.session_state.active_pdf = None
    st.session_state.active_page = 1
    st.session_state["pdf_slider"] = 1

    if start_new_session:
        st.session_state.session_id = uuid.uuid4().hex[:10]
        new_upload_dir = BASE_UPLOAD_ROOT / st.session_state.session_id
        new_upload_dir.mkdir(parents=True, exist_ok=True)


def index_uploaded_folder(clear_existing: bool = True) -> tuple[bool, str]:
    """Index only PDFs in this session's UPLOAD_DIR into this session's Chroma store."""
    if clear_existing:
        _reset_test_collection()

    pages = load_pdfs(str(UPLOAD_DIR))
    if not pages:
        return False, "No readable text found in uploaded PDF(s)."

    chunks = chunk_pages(pages, chunk_size=700, chunk_overlap=120)
    if not chunks:
        return False, "Could not create text chunks from the uploaded PDF(s)."

    emb = _get_embedding_fn()
    client = chromadb.PersistentClient(path=CHROMA_TEST_DIR)
    Chroma.from_texts(
        texts=[c["text"] for c in chunks],
        embedding=emb,
        metadatas=[
            {"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]}
            for c in chunks
        ],
        ids=[c["chunk_id"] for c in chunks],
        client=client,
        collection_name=TEST_COLLECTION,
    )
    return (
        True,
        f"Indexed {len(chunks)} chunks across {len(get_uploaded_pdfs())} PDF(s) "
        f"(Session: {SESSION_ID}).",
    )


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


def render_highlighted_page(
    pdf_path: Path,
    page_num: int,
    snippets: list[str],
    answer_text: str = "",
    query_text: str = "",
) -> tuple[bytes, int]:
    doc = fitz.open(str(pdf_path))
    safe_page = max(1, min(page_num, len(doc)))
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

    pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8))
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes, highlights


# Session state defaults
if "rag_result" not in st.session_state:
    st.session_state.rag_result = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "active_pdf" not in st.session_state:
    st.session_state.active_pdf = None
if "active_page" not in st.session_state:
    st.session_state.active_page = 1

uploaded_pdfs = get_uploaded_pdfs()
if st.session_state.active_pdf not in uploaded_pdfs:
    st.session_state.active_pdf = uploaded_pdfs[0] if uploaded_pdfs else None

# ---------------- SIDEBAR: SESSION ISOLATED UPLOAD ----------------
with st.sidebar:
    st.caption(f"Isolated Session ID: `{SESSION_ID}`")
    st.header(f"1. Upload PDFs (Max {MAX_UPLOAD_PDFS})")

    files = st.file_uploader(
        f"Choose up to {MAX_UPLOAD_PDFS} PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{SESSION_ID}",
    )
    if files and len(files) > MAX_UPLOAD_PDFS:
        st.warning(
            f"You selected {len(files)} files. Only the first {MAX_UPLOAD_PDFS} will be indexed."
        )

    if st.button("Upload & Index PDFs", type="primary", use_container_width=True):
        if not files:
            st.warning("Please select at least one PDF first.")
        else:
            clear_session_data(start_new_session=False)
            selected_files = files[:MAX_UPLOAD_PDFS]
            saved = []
            for f in selected_files:
                dest = UPLOAD_DIR / f.name
                dest.write_bytes(f.getbuffer())
                saved.append(f.name)

            with st.spinner("Indexing uploaded PDFs in your isolated session..."):
                ok, msg = index_uploaded_folder(clear_existing=True)

            st.session_state.active_pdf = saved[0] if saved else None
            st.session_state.active_page = 1
            st.session_state["pdf_slider"] = 1

            if ok:
                st.success(msg)
            else:
                st.error(msg)
            st.rerun()

    col_reset_1, col_reset_2 = st.columns(2)
    if col_reset_1.button("Clear Files", use_container_width=True):
        clear_session_data(start_new_session=False)
        st.rerun()
    if col_reset_2.button("New Session", use_container_width=True):
        clear_session_data(start_new_session=True)
        st.rerun()

    st.divider()
    st.header("2. Mode & Retrieval")
    mode = st.radio("Select Mode", ["Ask Question", "Compare Uploaded PDFs"])

    current_uploaded = get_uploaded_pdfs()
    if mode == "Ask Question":
        top_k = st.slider("Retrieved chunks (Top-K)", min_value=2, max_value=12, value=6)
    else:
        compare_selection = st.multiselect(
            "PDFs to compare",
            options=current_uploaded,
            default=current_uploaded,
        )
        per_paper_k = st.slider("Chunks per PDF", min_value=1, max_value=5, value=3)
        pool_k = st.slider("Total candidate chunks", min_value=6, max_value=30, value=20)

# ---------------- SPLIT SCREEN: LEFT PDF VIEWER | RIGHT Q&A / COMPARE ----------------
left_col, right_col = st.columns([1.1, 1.1], gap="large")

with right_col:
    st.subheader("Write Your Query")
    default_placeholder = (
        "e.g., What is the main objective and key finding in this document?"
        if mode == "Ask Question"
        else "e.g., Compare the objectives, datasets, methods, and key findings across these PDFs."
    )
    question = st.text_area(
        "Enter your question or comparison prompt",
        placeholder=default_placeholder,
        height=95,
    )

    btn_label = "Ask Question" if mode == "Ask Question" else "Generate Comparison Table"
    if st.button(btn_label, type="primary", use_container_width=True):
        pdfs_now = get_uploaded_pdfs()
        if not pdfs_now:
            st.warning(
                f"Please upload up to {MAX_UPLOAD_PDFS} PDFs and click 'Upload & Index PDFs' first."
            )
        elif not Path(CHROMA_TEST_DIR).exists():
            st.warning("Click 'Upload & Index PDFs' first so your uploaded files are indexed.")
        elif not question.strip():
            st.warning("Please write a query first.")
        else:
            with st.spinner("Retrieving passages and generating response..."):
                if mode == "Ask Question":
                    res = answer_question(
                        question.strip(),
                        k=top_k,
                        persist_dir=CHROMA_TEST_DIR,
                        collection_name=TEST_COLLECTION,
                    )
                    res["display_text"] = res["answer"]
                else:
                    target_pdfs = compare_selection if compare_selection else pdfs_now
                    res = compare_papers(
                        question.strip(),
                        papers=target_pdfs,
                        per_paper_k=per_paper_k,
                        pool_k=pool_k,
                        persist_dir=CHROMA_TEST_DIR,
                        collection_name=TEST_COLLECTION,
                    )
                    res["display_text"] = res["comparison"]

            st.session_state.rag_result = res
            st.session_state.last_query = question.strip()

            if res.get("sources"):
                src0 = res["sources"][0]["source"]
                pg0 = int(res["sources"][0]["page"])
                if src0 in pdfs_now:
                    st.session_state.active_pdf = src0
                    st.session_state.active_page = pg0
                    st.session_state["pdf_slider"] = pg0

    res = st.session_state.rag_result
    if res:
        m1, m2, m3 = st.columns(3)
        m1.metric("Model", res.get("model_used") or "N/A")
        m2.metric("Latency", f"{res.get('latency_sec', 0.0)}s")
        m3.metric("Est. Cost", f"${res.get('cost_usd', 0.0):.6f}")

        st.markdown("#### Result")
        st.markdown(res.get("display_text") or "_No output generated._")

        cited_pairs = []
        seen_pairs = set()
        for s in res.get("sources", []):
            pair = (s["source"], int(s["page"]))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                cited_pairs.append(pair)

        if cited_pairs:
            st.markdown("#### Cited Sources (Click to View & Highlight)")
            b_cols = st.columns(min(3, len(cited_pairs)))
            for i, (fname, pno) in enumerate(cited_pairs):
                if b_cols[i % len(b_cols)].button(
                    f"{fname} — p. {pno}",
                    key=f"cited_btn_{SESSION_ID}_{fname}_{pno}_{i}",
                    use_container_width=True,
                ):
                    st.session_state.active_pdf = fname
                    st.session_state.active_page = pno
                    st.session_state["pdf_slider"] = pno
                    st.rerun()

with left_col:
    st.subheader("PDF Viewer")
    current_pdfs = get_uploaded_pdfs()
    if not current_pdfs:
        st.info(
            f"Upload up to {MAX_UPLOAD_PDFS} PDFs on the sidebar and click **Upload & Index PDFs**."
        )
    else:
        active_file = (
            st.session_state.active_pdf
            if st.session_state.active_pdf in current_pdfs
            else current_pdfs[0]
        )
        picked = st.selectbox(
            "Select PDF to inspect",
            current_pdfs,
            index=current_pdfs.index(active_file),
        )
        if picked != active_file:
            st.session_state.active_pdf = picked
            st.session_state.active_page = 1
            st.session_state["pdf_slider"] = 1
            active_file = picked

        pdf_path = UPLOAD_DIR / active_file
        with fitz.open(str(pdf_path)) as doc:
            total_pages = max(1, len(doc))

        pg_val = max(1, min(int(st.session_state.active_page), total_pages))
        if "pdf_slider" not in st.session_state:
            st.session_state["pdf_slider"] = pg_val
        else:
            st.session_state["pdf_slider"] = max(
                1, min(int(st.session_state["pdf_slider"]), total_pages)
            )

        if total_pages <= 1:
            selected_page = 1
            st.session_state["pdf_slider"] = 1
            st.info("Single-page PDF (Page 1 of 1)")
        else:
            selected_page = st.slider(
                "Slide to browse PDF page",
                min_value=1,
                max_value=total_pages,
                key="pdf_slider",
            )
        st.session_state.active_page = int(selected_page)

        snippets = []
        if res and res.get("sources"):
            snippets = [
                s["text"]
                for s in res["sources"]
                if s["source"] == active_file and int(s["page"]) == st.session_state.active_page
            ]

        img_bytes, hit_count = render_highlighted_page(
            pdf_path,
            st.session_state.active_page,
            snippets,
            answer_text=res.get("display_text", "") if res else "",
            query_text=st.session_state.last_query,
        )

        st.caption(
            f"File: {active_file} • Page {st.session_state.active_page} of {total_pages} • "
            f"{hit_count} highlight(s)"
        )
        st.image(img_bytes, use_container_width=True)