import re
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _clean_page_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Join words broken across lines with a hyphen when followed by a lowercase letter
    text = re.sub(r"(\w+)-\s*\n\s*([a-z])", r"\1\2", text)
    # Collapse 3+ newlines into double newline to preserve paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize spaces/tabs while keeping newlines
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_pdfs(folder_path: str) -> list[dict]:
    records = []
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"PDF folder not found: {folder_path}")

    for pdf_file in sorted(folder.glob("*.pdf")):
        reader = PdfReader(str(pdf_file))
        for page_num, page in enumerate(reader.pages, start=1):
            cleaned = _clean_page_text(page.extract_text() or "")
            if cleaned:
                records.append({
                    "source": pdf_file.name,
                    "page": page_num,
                    "text": cleaned,
                })
    return records


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for item in pages:
        splits = splitter.split_text(item["text"])
        for idx, piece in enumerate(splits):
            chunks.append({
                "source": item["source"],
                "page": item["page"],
                "chunk_id": f"{item['source']}_p{item['page']}_c{idx}",
                "text": piece,
            })
    return chunks


if __name__ == "__main__":
    pages = load_pdfs("data/papers")
    print(f"Loaded {len(pages)} non-empty pages.")

    for size in [500, 700, 1000]:
        chunks = chunk_pages(pages, chunk_size=size, chunk_overlap=120)
        avg_len = round(sum(len(c["text"]) for c in chunks) / len(chunks), 1) if chunks else 0
        print(f"chunk_size={size} -> {len(chunks)} chunks | avg len={avg_len}")