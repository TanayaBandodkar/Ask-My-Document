from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.ingest import load_pdfs, chunk_pages

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = "data/chroma_db"
COLLECTION_NAME = "research_papers"


def build_vectorstore(
    papers_dir: str = "data/papers",
    persist_dir: str = PERSIST_DIR,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> Chroma:
    pages = load_pdfs(papers_dir)
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    docs = [
        Document(
            page_content=c["text"],
            metadata={
                "source": c["source"],
                "page": c["page"],
                "chunk_id": c["chunk_id"],
            },
        )
        for c in chunks
    ]

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore


def get_retriever(persist_dir: str = PERSIST_DIR, k: int = 4):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})

def get_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


if __name__ == "__main__":
    vs = build_vectorstore()
    print("Vector store built successfully.")

    query = "What dataset and evaluation metrics are used?"
    results = vs.similarity_search_with_score(query, k=3)
    for doc, score in results:
        print(f"\n[score={score:.4f}] {doc.metadata['source']} (p.{doc.metadata['page']})")
        print(doc.page_content[:220].replace("\n", " "))