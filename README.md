# Ask My Docs — Grounded PDF Q&A & Comparison Studio

A visual Retrieval-Augmented Generation (RAG) workspace for researching PDFs. Upload up to 5 documents in an isolated browser session, ask grounded questions with clickable page citations, inspect answer-aligned yellow highlights rendered directly onto the PDF page, or generate side-by-side Markdown comparison tables.

## Screenshots

> Save your three UI screenshots into a `docs/` folder in the repository with these filenames to render them directly on GitHub:

![Empty workspace: isolated session badge, light/dark pastel theme toggle, and split-screen layout](docs/ui_home.png)

![Grounded Q&A mode: yellow sentence-level evidence highlights rendered via PyMuPDF with clickable page citations](docs/ui_qa_highlight.png)

![Compare Table mode: side-by-side multi-document comparison table with latency, model, and cost metrics](docs/ui_compare_table.png)

## Setup

Requires **Python 3.11 or 3.12**.

```bash
git clone [https://github.com/TanayaBandodkar/Ask-My-Document.git](https://github.com/TanayaBandodkar/Ask-My-Document.git)
cd Ask-My-Document
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your LLM API key (e.g., GROQ_API_KEY or OPENAI_API_KEY)
