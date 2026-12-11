import os
import time
from collections import defaultdict
from dotenv import load_dotenv
from litellm import completion, completion_cost
from src.retriever import get_retriever

load_dotenv(override=True)

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "groq/openai/gpt-oss-20b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "groq/openai/gpt-oss-120b")


def _call_llm(
    prompt: str,
    temperature: float = 0.15,
    max_tokens: int = 2500,
) -> tuple[str, str, float, float]:
    start_time = time.perf_counter()
    model_used = PRIMARY_MODEL

    try:
        response = completion(
            model=PRIMARY_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=45,
        )
    except Exception as primary_err:
        if FALLBACK_MODEL and FALLBACK_MODEL != PRIMARY_MODEL:
            print(f"[warn] Primary model failed ({primary_err}); trying fallback {FALLBACK_MODEL}")
            model_used = FALLBACK_MODEL
            response = completion(
                model=FALLBACK_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=45,
            )
        else:
            raise primary_err

    latency_sec = round(time.perf_counter() - start_time, 3)
    try:
        cost_usd = float(completion_cost(completion_response=response))
    except Exception:
        cost_usd = 0.0

    raw_content = response.choices[0].message.content
    content = (raw_content or "").strip()
    return content, model_used, latency_sec, cost_usd


def _format_docs(docs: list) -> tuple[str, list[dict]]:
    blocks = []
    sources = []

    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        raw_page = d.metadata.get("page", 1)
        try:
            page_num = int(raw_page)
        except (ValueError, TypeError):
            page_num = 1

        sources.append({
            "source": src,
            "page": page_num,
            "text": d.page_content,
        })
        blocks.append(f"[Excerpt {i} | File: {src} | Page: {page_num}]\n{d.page_content}")

    return "\n\n---\n\n".join(blocks), sources


def _get_isolated_retriever(persist_dir: str, collection_name: str, k: int):
    """Build a Chroma retriever pointed strictly at the isolated test collection."""
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    import src.retriever as r_mod

    if hasattr(r_mod, "get_embeddings"):
        embedding_fn = r_mod.get_embeddings()
    else:
        model_name = getattr(r_mod, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        embedding_fn = HuggingFaceEmbeddings(model_name=model_name)

    vs = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_fn,
        persist_directory=persist_dir,
    )
    return vs.as_retriever(search_kwargs={"k": k})


def answer_question(
    query: str,
    k: int = 6,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> dict:
    if persist_dir and collection_name:
        retriever = _get_isolated_retriever(persist_dir, collection_name, k=k)
    else:
        retriever = get_retriever(k=k)

    docs = retriever.invoke(query)

    if not docs:
        return {
            "answer": "I could not find relevant context in the uploaded PDF.",
            "sources": [],
            "latency_sec": 0.0,
            "cost_usd": 0.0,
            "model_used": None,
        }

    context_text, sources = _format_docs(docs)

    prompt = (
        "Answer the question using ONLY the provided document excerpts.\n"
        "Rules:\n"
        "1. Cite the actual file name and page number after every claim, e.g., [report.pdf, p. 2]. Never write the literal word 'File'.\n"
        "2. Do NOT add external definitions or assumptions not stated in the excerpts.\n"
        "3. If a detail is missing from the excerpts, explicitly state 'Not stated in retrieved excerpts.'\n"
        "4. Use clean plain text and bullet points—do NOT use HTML tags like <br>.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}"
    )

    answer_text, model_used, latency_sec, cost_usd = _call_llm(prompt)
    return {
        "answer": answer_text,
        "sources": sources,
        "latency_sec": latency_sec,
        "cost_usd": cost_usd,
        "model_used": model_used,
    }


def compare_papers(
    query: str,
    papers: list[str] | None = None,
    per_paper_k: int = 3,
    pool_k: int = 24,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> dict:
    if persist_dir and collection_name:
        retriever = _get_isolated_retriever(persist_dir, collection_name, k=pool_k)
    else:
        retriever = get_retriever(k=pool_k)

    all_docs = retriever.invoke(query)

    if not all_docs:
        return {
            "comparison": "No relevant chunks found across the selected documents.",
            "papers_compared": [],
            "sources": [],
            "latency_sec": 0.0,
            "cost_usd": 0.0,
            "model_used": None,
        }

    grouped = defaultdict(list)
    for doc in all_docs:
        src = doc.metadata.get("source", "unknown")
        if papers is None or src in papers:
            if len(grouped[src]) < per_paper_k:
                grouped[src].append(doc)

    selected_docs = [doc for docs in grouped.values() for doc in docs]
    if not selected_docs:
        return {
            "comparison": f"No chunks matched the requested documents: {papers}.",
            "papers_compared": [],
            "sources": [],
            "latency_sec": 0.0,
            "cost_usd": 0.0,
            "model_used": None,
        }

    context_text, sources = _format_docs(selected_docs)
    paper_list = ", ".join(grouped.keys())

    prompt = (
        f"Compare the following documents on the question: \"{query}\"\n"
        f"Documents to cover: {paper_list}\n\n"
        "Instructions:\n"
        "- Base every point strictly on the provided excerpts.\n"
        "- Start with a clean Markdown comparison table comparing each document across key aspects/criteria relevant to the question, including inline citations like [doc.pdf, p. 2].\n"
        "- Follow the table with concise bullet points per document for nuance and details.\n"
        "- Cite the actual file name and page number after each claim, e.g., [doc.pdf, p. 3]. Never write the literal word 'File'.\n"
        "- Do NOT use HTML tags such as <br>.\n"
        "- If a detail is missing from a document's excerpts, write 'Not stated in retrieved excerpts.'\n\n"
        f"Context:\n{context_text}"
    )

    comparison_text, model_used, latency_sec, cost_usd = _call_llm(prompt)
    return {
        "comparison": comparison_text,
        "papers_compared": list(grouped.keys()),
        "sources": sources,
        "latency_sec": latency_sec,
        "cost_usd": cost_usd,
        "model_used": model_used,
    }