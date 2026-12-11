# Ask My Docs — Grounded PDF Q&A & Comparison Studio

A visual Retrieval-Augmented Generation (RAG) web app for reading, questioning, and comparing PDF research papers and documents. It extracts page-level text, splits it into overlapping chunks, retrieves relevant passages for a question or multi-paper comparison, and generates responses grounded in those passages with clickable page citations and visual highlighting directly on the PDF.

## Table of Contents

- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Visuals & Demos](#visuals--demos)
- [Architecture](#architecture)
- [Prerequisites & Installation](#prerequisites--installation)
- [Usage & Examples](#usage--examples)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Key Features

- **Multi-PDF Upload (Up to 5 Files):** Upload and index up to 5 PDFs in a single browser session.
- **Isolated Sessions:** Every browser session uses an `X-Session-ID` to isolate uploaded PDFs and ChromaDB vector stores per session, with one-click session reset.
- **Visual PDF Highlighting:** Renders PDF pages with PyMuPDF (`fitz`) and highlights answer-supporting lines directly on the page.
- **Interactive Page Deck & Citations:** Browse pages via a visual page strip and click any citation chip to jump straight to that document and page.
- **Q&A & Comparison Table Modes:** Ask grounded questions with source citations or generate structured Markdown comparison tables across uploaded PDFs.
- **Light & Dark Pastel UI:** Zero-build custom frontend (`static/index.html`) with theme switching plus model, latency, and estimated cost readouts.
- **Streamlit & Script Support:** Includes an earlier Streamlit interface (`app.py`) and standalone scripts under `src/`.

## Tech Stack

- **Language:** Python 3.11+
- **Backend & Web UI:** FastAPI, Uvicorn, Vanilla HTML/CSS/JavaScript (plus Streamlit in `app.py`)
- **PDF & Text Processing:** PyMuPDF (`fitz`), `pypdf`, LangChain text splitters
- **Embeddings & Vector Store:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, LangChain Chroma, ChromaDB
- **LLM Routing:** LiteLLM (configured with Groq by default, or any LiteLLM-supported provider)
- **Config & Containerization:** `python-dotenv`, Docker

## Visuals & Demos

> Save your image files under `docs/` in the repository so they display automatically on GitHub.

### Workflow Diagram

![Ask My Docs architecture and workflow diagram](docs/architecture_workflow.png)

### App Screenshots

![Empty workspace: isolated session badge, light/dark pastel theme toggle, and split-screen layout](docs/ui_home.png)

![Grounded Q&A mode: yellow sentence-level evidence highlights rendered via PyMuPDF with clickable page citations](docs/ui_qa_highlight.png)

![Compare Table mode: side-by-side multi-document comparison table with latency, model, and cost metrics](docs/ui_compare_table.png)

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser UI (static/index.html)"]
        U1["Upload up to 5 PDFs<br/>(X-Session-ID)"]
        U2["Ask Question or<br/>Compare PDFs"]
        U3["Page Deck &<br/>Citation Chips"]
        U4["Highlighted PDF<br/>Page Viewer"]
    end

    subgraph Backend["FastAPI Server (api.py)"]
        ING["src/ingest.py<br/>Extract & Chunk"]
        RAG["src/rag_pipeline.py<br/>Q&A & Compare Table"]
        HL["PyMuPDF Highlighter<br/>/page-image"]
    end

    subgraph Storage["Isolated Session Storage"]
        FILES[("Session PDFs<br/>data/sessions/&lt;id&gt;/")]
        CHROMA[("Session ChromaDB<br/>chroma_sessions/&lt;id&gt;/")]
    end

    EMB["MiniLM Embeddings<br/>(all-MiniLM-L6-v2)"]
    LLM["LiteLLM Provider<br/>(Groq / OpenAI / etc.)"]

    U1 -->|POST /upload| ING
    ING --> FILES
    ING --> EMB --> CHROMA

    U2 -->|POST /ask or /compare| RAG
    RAG <-->|Retrieve Chunks| CHROMA
    RAG <-->|Generate Grounded Response| LLM
    RAG -->|Answer + Sources| U2

    U2 --> U3
    U3 -->|POST /page-image| HL
    FILES --> HL
    HL -->|Annotated PNG| U4
