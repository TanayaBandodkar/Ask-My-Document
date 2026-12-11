# Ask My Docs — Grounded PDF Q&A & Comparison Studio

A visual Retrieval-Augmented Generation (RAG) web app for researching PDFs. Instead of hunting through dense pages or worrying about answers made up out of thin air, you can upload up to 5 PDFs in an isolated session, ask grounded questions with clickable page links, see matching lines highlighted right on the PDF page, and compare documents side by side in a table.

## Key Features

- **Multi-PDF Upload (Up to 5 Files):** Upload and index up to 5 PDFs at a time.
- **Isolated Sessions:** Every browser session gets its own separate files and search index (`X-Session-ID`), keeping sessions private and easy to reset.
- **Visual Page Highlights:** Highlights answer-supporting lines directly on the rendered PDF page so you can verify facts visually.
- **Interactive Page Deck & Citations:** Browse pages via a visual page strip and click any citation pill to jump straight to that document and page.
- **Q&A & Comparison Table Modes:** Ask direct questions with source citations or generate structured Markdown comparison tables across multiple PDFs.
- **Light & Dark Pastel UI:** Zero-build custom interface (`static/index.html`) with theme switching plus model, response time, and cost readouts.

## Tech Stack

- **Backend & API:** Python 3.11/3.12, FastAPI, Uvicorn
- **Search, Embeddings & LLM:** ChromaDB, HuggingFace Embeddings (`all-MiniLM-L6-v2`), LiteLLM
- **PDF Rendering & Highlighting:** PyMuPDF (`fitz`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript

## Visuals & Demos

### Workflow Diagram


![Ask My Docs workflow diagram](docs/architecture_workflow.png)

### App Screenshots
![Empty workspace: isolated session badge, light/dark pastel theme toggle, and split-screen layout](docs/ui_home.png)

![Grounded Q&A mode: yellow sentence-level evidence highlights rendered via PyMuPDF with clickable page citations](docs/ui_qa_highlight.png)

![Compare Table mode: side-by-side multi-document comparison table with latency, model, and cost metrics](docs/ui_compare_table.png)

# Smart Research

Smart Research is a local-first retrieval-augmented generation (RAG) application for reading, questioning, and comparing PDF research papers. It extracts page-level text, creates semantic chunks, retrieves only the most relevant passages, and asks a Groq-hosted model to produce an answer grounded in those passages with file and page citations. It solves the problem of getting generic or unsupported answers from large document collections by showing the evidence behind every response and highlighting it in the original PDF.

## Tech Stack

- **Language:** Python 3.11+
- **Interfaces:** Streamlit and a FastAPI backend with a responsive HTML/CSS/JavaScript frontend
- **Document processing:** `pypdf`, PyMuPDF (`fitz`), and LangChain text splitters
- **Retrieval:** LangChain Chroma, ChromaDB, and `sentence-transformers/all-MiniLM-L6-v2` embeddings
- **Generation:** LiteLLM with Groq (`groq/llama-3.1-8b-instant` by default)
- **Configuration:** `python-dotenv`
- **Deployment:** Local Python environment or Docker

### Key Features

- Upload up to five PDFs in one browser session.
- Extract text page by page and split it into overlapping semantic chunks.
- Index each browser session in an isolated, persistent Chroma database.
- Retrieve relevant passages using local sentence-transformer embeddings.
- Generate grounded answers with the model, latency, and estimated cost metrics.
- Cite the source filename and page for every retrieved claim.
- Highlight supporting passages directly in the rendered PDF page.
- Compare multiple papers with a generated Markdown table and per-paper notes.
- Switch between a polished web interface and a Streamlit interface.
- Browse a local paper collection through the included CLI scripts.

## Architecture

```mermaid
flowchart LR
    A[User uploads PDFs] --> B[src/ingest.py]
    B --> C[Clean page text]
    C --> D[Recursive character chunks]
    D --> E[Hugging Face MiniLM embeddings]
    E --> F[(Session Chroma database)]

    Q[User question] --> G[Similarity retrieval]
    F --> G
    G --> H[Context with file and page metadata]
    H --> I[LiteLLM and Groq]
    I --> J[Grounded answer or comparison table]
    J --> K[PyMuPDF page highlighting]
```

### Demo Workflow

1. Open the web app and create a session.
2. Upload one or more PDFs and wait for indexing to finish.
3. Select **Q&A**, enter a question, and adjust **Top-K** if needed.
4. Read the answer and click a citation to open the cited page.
5. Inspect the automatically highlighted evidence in the PDF viewer.
6. Select **Compare Table** to compare methods, datasets, or findings across papers.

## Prerequisites

Before starting, install:

- Python 3.11 or newer
- `pip` and `venv`
- A [Groq API key](https://console.groq.com/keys)
- Internet access for the first embedding-model download and Groq requests
- At least 4 GB of available RAM for the local embedding model

## Installation

### 1. Enter the project directory

```bash
cd "Smart Research"
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install streamlit pymupdf chromadb fastapi uvicorn python-multipart
```

The second command installs the UI and API packages used by `app.py` and `api.py`.

### 4. Configure the environment

Copy the example configuration:

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

Edit `.env` and add your Groq key:

```env
GROQ_API_KEY=gsk_your_actual_key_here
PRIMARY_MODEL=groq/llama-3.1-8b-instant
FALLBACK_MODEL=groq/llama-3.1-8b-instant
```

Never commit `.env`. It is already listed in `.gitignore`.

### 5. Verify the installation

```bash
python -c "import fitz, streamlit, fastapi, chromadb; print('Dependencies ready')"
```

## Usage

### Run the web application

The FastAPI application serves the custom frontend at `http://localhost:8000`:

```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

You can also use the included launcher:

```bash
python api.py
```

### Run the Streamlit application

```bash
streamlit run app.py
```

Open `http://localhost:8501` if it does not open automatically.

### Index and search the included papers

Build the persistent local vector store and run the sample search:

```bash
python src/retriever.py
```

Expected output includes the number of indexed chunks followed by ranked results with similarity scores, filenames, and page numbers:

```text
Vector store built successfully.

[score=0.2814] paper.pdf (p. 4)
...
```

Inspect PDF extraction and chunk sizes without creating an index:

```bash
python src/ingest.py
```

### Use the REST API

Create a session:

```bash
curl -X POST http://127.0.0.1:8000/session/new
```

Upload a paper using the returned session ID:

```bash
curl -X POST http://127.0.0.1:8000/upload \
  -H "X-Session-ID: demo1234" \
  -F "files=@data/papers/Attention is all u need.pdf"
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: demo1234" \
  -d "{\"query\":\"What is the main architecture proposed in the paper?\",\"top_k\":6}"
```

Expected response shape:

```json
{
  "session_id": "demo1234",
  "answer": "The paper proposes ...",
  "sources": [
    {
      "source": "Attention is all u need.pdf",
      "page": 2,
      "text": "..."
    }
  ],
  "latency_sec": 1.482,
  "cost_usd": 0.00012,
  "model_used": "groq/llama-3.1-8b-instant"
}
```

Compare uploaded papers:

```bash
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: demo1234" \
  -d "{\"query\":\"Compare the datasets and evaluation metrics.\"}"
```

## Configuration

| Variable | Purpose | Example |
| --- | --- | --- |
| `GROQ_API_KEY` | Authenticates Groq API requests | `gsk_...` |
| `PRIMARY_MODEL` | Model used for the first generation attempt | `groq/llama-3.1-8b-instant` |
| `FALLBACK_MODEL` | Model used if the primary request fails | `groq/llama-3.1-8b-instant` |

Any other LiteLLM-supported provider can be selected by changing the model names and adding that provider's API-key variable to `.env`.

## Project Structure

```text
Smart Research/
├── app.py                    # Streamlit interface
├── api.py                    # FastAPI routes and session management
├── static/
│   └── index.html            # Responsive web interface
├── src/
│   ├── __init__.py
│   ├── ingest.py             # PDF extraction, cleanup, and chunking
│   ├── retriever.py          # Embeddings, Chroma index, and retrieval
│   └── rag_pipeline.py       # Grounded Q&A and paper comparison
├── data/
│   ├── papers/               # Local research-paper collection
│   ├── chroma_db/            # Persistent index for local papers
│   ├── sessions/             # Uploaded files for browser sessions
│   └── uploaded_test/        # Local upload test data
├── chroma_sessions/          # Isolated Chroma stores for web sessions
├── notebooks/
│   └── 01_chunking_test.ipynb
├── requirements.txt
├── Dockerfile
├── .env.example
├── .env                      # Local secrets; excluded from Git
└── README.md
```

## Troubleshooting

- **`401 Unauthorized`:** Confirm that `GROQ_API_KEY` contains a complete key in `.env`, then restart the server.
- **First indexing is slow:** The MiniLM embedding model downloads on first use; later runs reuse the local cache.
- **No text is extracted:** The PDF is likely image-only or scanned. Run OCR before uploading it.
- **A module is missing:** Confirm the virtual environment is active and rerun the installation commands.
- **Port already in use:** Run the web app on another port, for example `uvicorn api:app --port 8001`.
- **API key errors:** Keep `.env` local, never paste its value into source code, and do not commit it.

## License

This project is provided for educational and research use. Add a repository-specific license before distributing it publicly.
