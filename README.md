# Ask My Docs — Grounded PDF Q&A & Comparison Studio

A visual Retrieval-Augmented Generation (RAG) web app for researching PDFs. Instead of hunting through dense pages or worrying about answers made up out of thin air, you can upload up to 5 PDFs in an isolated session, ask grounded questions with clickable page links, see matching lines highlighted right on the PDF page, and compare documents side by side in a table.

## Table of Contents

- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Visuals & Demos](#visuals--demos)
- [Prerequisites & Installation](#prerequisites--installation)
- [Usage & Examples](#usage--examples)
- [Project Structure](#project-structure)
- [Roadmap & Known Issues](#roadmap--known-issues)
- [Contributing](#contributing)
- [Credits & Contact](#credits--contact)
- [License](#license)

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

## Prerequisites & Installation

- **Python:** Version **3.11 or 3.12**
- **LLM API Key:** An API key for your chosen LiteLLM-supported provider (such as Groq or OpenAI)

Follow these steps to set up and run the project locally:

1. **Clone the repository**
   ```bash
   git clone [https://github.com/TanayaBandodkar/Ask-My-Document.git](https://github.com/TanayaBandodkar/Ask-My-Document.git)
   cd Ask-My-Document
