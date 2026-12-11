# Ask My Docs — Grounded PDF Q&A & Comparison Studio

A visual Retrieval-Augmented Generation (RAG) web app for reading, questioning, and comparing PDF research papers and documents. It extracts page-level text, splits it into overlapping chunks, retrieves relevant passages for a question or multi-paper comparison, and generates responses grounded in those passages with clickable page citations and visual highlighting directly on the PDF.

## Key Features

- **Multi-PDF Upload (Up to 5 Files):** Upload and index up to 5 PDFs in a single browser session.
- **Isolated Sessions:** Every browser session uses an Session-ID to isolate uploaded PDFs and ChromaDB vector stores per session, with one-click session reset.
- **Visual PDF Highlighting:** Renders PDF pages with PyMuPDF and highlights answer-supporting lines directly on the page.
- **Interactive Page Deck & Citations:** Browse pages via a visual page strip and click any citation chip to jump straight to that document and page.
- **Q&A & Comparison Table Modes:** Ask grounded questions with source citations or generate structured Markdown comparison tables across uploaded PDFs.
- **Light & Dark Pastel UI:** Zero-build custom frontend with theme switching plus model, latency, and estimated cost readouts.

## Tech Stack

- **Language:** Python 3.11+
- **Backend & Web UI:** FastAPI, Uvicorn, Vanilla HTML/CSS/JavaScript (plus Streamlit in `app.py`)
- **PDF & Text Processing:** PyMuPDF (`fitz`), `pypdf`, LangChain text splitters
- **Embeddings & Vector Store:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, LangChain Chroma, ChromaDB
- **LLM Routing:** LiteLLM (configured with Groq by default, or any LiteLLM-supported provider)
- **Config & Containerization:** `python-dotenv`, Docker

## Configuration

| Variable | Purpose | Example |
| --- | --- | --- |
| `GROQ_API_KEY` | Authenticates Groq API requests | `gsk_...` |
| `PRIMARY_MODEL` | Model used for the first generation attempt | `groq/llama-3.1-8b-instant` |
| `FALLBACK_MODEL` | Model used if the primary request fails | `groq/llama-3.1-8b-instant` |

Any other LiteLLM-supported provider can be selected by changing the model names and adding that provider's API-key variable to `.env`.

## Prerequisites

Before starting, install:

- Python 3.11 or newer
- `pip` and `venv`
- A [Groq API key](https://console.groq.com/keys)
- Internet access for the first embedding-model download and Groq requests
- At least 4 GB of available RAM for the local embedding model

### Demo Workflow

1. Open the web app and create a session.
2. Upload one or more PDFs and wait for indexing to finish.
3. Select **Q&A**, enter a question, and adjust **Top-K** if needed.
4. Read the answer and click a citation to open the cited page.
5. Inspect the automatically highlighted evidence in the PDF viewer.
6. Select **Compare Table** to compare methods, datasets, or findings across papers.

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


### App Screenshots

![Empty workspace: isolated session badge, light/dark pastel theme toggle, and split-screen layout](docs/ui_home.png)

![Grounded Q&A mode: yellow sentence-level evidence highlights rendered via PyMuPDF with clickable page citations](docs/ui_qa_highlight.png)

![Compare Table mode: side-by-side multi-document comparison table with latency, model, and cost metrics](docs/ui_compare_table.png)


## Project Structure
Ask-My-Document/
├── api.py                    # FastAPI routes, session isolation, and PyMuPDF page highlighter
├── app.py                    # Earlier Streamlit prototype
├── static/
│   └── index.html            # Zero-build split-screen UI (light/dark pastel themes)
├── src/
│   ├── __init__.py
│   ├── ingest.py             # PDF text loading and chunking
│   ├── retriever.py          # Embeddings and ChromaDB retrieval
│   ├── rag_pipeline.py       # Grounded Q&A, multi-paper comparison, and LiteLLM calls
│   └── eval.py               # Evaluation helpers
├── data/
│   ├── papers/               # Sample PDF documents
│   ├── chroma_db/            # Local persistent vector index
│   └── sessions/             # Per-session uploaded PDFs (gitignored)
├── chroma_sessions/          # Per-session Chroma stores (gitignored)
├── docs/                     # UI screenshots and workflow diagram
├── notebooks/
│   └── 01_chunking_test.ipynb
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md


