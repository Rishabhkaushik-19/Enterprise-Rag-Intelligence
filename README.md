# Enterprise RAG Intelligence

An end-to-end **Retrieval-Augmented Generation (RAG)** platform for ingesting enterprise documents (`PDF`, `DOCX`, `TXT`), indexing them into a hybrid semantic + lexical search pipeline, generating citation-backed answers with strict abstention controls, and evaluating both retrieval and generation quality through a FastAPI backend, CLI scripts, and a built-in web UI.

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
  - [Web Application & API](#web-application--api)
  - [CLI & Demo Scripts](#cli--demo-scripts)
  - [Running Tests](#running-tests)
- [API Reference](#api-reference)
- [Evaluation Framework](#evaluation-framework)
- [Author](#author)

---

## Key Features

- **Multi-Format Document Ingestion**: Parses `.pdf` (page-by-page via PyMuPDF), `.docx` (paragraphs and tables via `python-docx`), and `.txt` files, generating deterministic SHA-256 `document_id`s.
- **Text Cleaning & Page-Aware Chunking**: Normalizes whitespace/line endings and splits documents with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`) while preserving cross-page carryover and page-number metadata.
- **Dense Vector Storage (Qdrant)**: Embeds chunks into 384-dimensional normalized vectors (`sentence-transformers/all-MiniLM-L6-v2`) and upserts them idempotently into Qdrant (`Distance.COSINE`) with payload indexes on `document_id` and `file_type`.
- **Hybrid Retrieval + Reranking**: Combines Qdrant dense vector search and in-memory `BM25Okapi` sparse lexical search via **Reciprocal Rank Fusion (RRF, `k=60`)**, followed by **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Grounded Generation & Citations**: Builds source-tagged context blocks (`[S1]`, `[S2]`, ...), enforces strict context-only answering, extracts/validates citations against retrieved sources, and abstains cleanly (`INSUFFICIENT_CONTEXT`) when evidence is missing.
- **Resilient Groq LLM Integration**: Uses `GroqLLM` configured via `.env` (`openai/gpt-oss-120b` by default) with automatic `RateLimitError` fallback (`openai/gpt-oss-20b`) and exponential backoff retries.
- **Full RAG Evaluation Pipeline**: Computes deterministic retrieval metrics (`precision@k`, `recall@k`, `mrr`, `hit_rate@k`, `ndcg@k`), LLM-as-a-judge generation metrics (`faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`), abstention rate, and latency breakdowns.
- **Web Workspace UI**: Built-in single-page interface served by FastAPI with **Overview**, **Documents**, **AI Workspace**, and **Evaluation Lab** views.

---

## Architecture

### System Overview

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion & Indexing"]
        D["Raw Docs<br/>(PDF / DOCX / TXT)"] --> P["Parser<br/>(PyMuPDF / python-docx)"]
        P --> C["Cleaner &<br/>Page-Aware Chunker"]
        C --> E["EmbeddingService<br/>(all-MiniLM-L6-v2)"]
        E --> Q[("Qdrant Vector DB<br/>(document_chunks)")]
        Q --> BM["SparseRetriever<br/>(BM25Okapi Index)"]
    end

    subgraph Retrieval["2. Hybrid Retrieval & Reranking"]
        U["User Question"] --> DR["DenseRetriever<br/>(Qdrant Cosine, top 20)"]
        U --> SR["SparseRetriever<br/>(BM25, top 20)"]
        DR --> RRF["HybridRetriever<br/>(RRF k=60)"]
        SR --> RRF
        RRF --> RR["CrossEncoder Reranker<br/>(ms-marco-MiniLM-L-6-v2, top 5)"]
    end

    subgraph Generation["3. Grounded Generation"]
        RR --> CB["ContextBuilder<br/>([S1]..[S5] + Source Map)"]
        CB --> PB["PromptBuilder"]
        PB --> LLM["GroqLLM<br/>(Primary + Fallback)"]
        LLM --> CV["Citation Validator &<br/>Abstention Check"]
        CV --> RES["RAGResponse"]
    end

    Q -.-> DR
```

### Pipeline Stages

1. **Ingestion (`app/ingestion/`)**
   - `parser.py` extracts text and page structure (`DocumentPage` for PDFs) and computes a SHA-256 `document_id`.
   - `cleaner.py` standardizes line breaks, removes null bytes, and collapses excess whitespace.
   - `chunker.py` splits text recursively, adds up to `250` chars of previous-page carryover on PDF page boundaries, and assigns deterministic `uuid5` chunk IDs.
2. **Embedding & Vector Store (`app/embeddings/`, `app/vectorstore/`)**
   - `EmbeddingService` encodes chunks and queries into normalized 384-d vectors.
   - `QdrantStore` manages the `document_chunks` collection, enforces vector dimensions, indexes `document_id` and `file_type`, and performs filtered similarity search.
3. **Retrieval & Reranking (`app/retrieval/`)**
   - `DenseRetriever` queries Qdrant (`candidate_limit=20`).
   - `SparseRetriever` tokenizes stored Qdrant payloads (`\b\w+\b`) and scores them with `BM25Okapi` (`candidate_limit=20`).
   - `HybridRetriever` merges dense and sparse rankings using RRF (`1 / (60 + rank)`).
   - `Reranker` scores `(query, chunk_text)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` and selects the top `5` chunks.
4. **Generation (`app/generation/`)**
   - `ContextBuilder` formats up to `12,000` characters of context tagged with `[S1]`..`[S5]` and constructs a `source_map` of `Citation` objects.
   - `PromptBuilder` instructs the LLM to treat context as untrusted reference data, cite sources as `[S1]`, or output `INSUFFICIENT_CONTEXT`.
   - `RAGGenerator` strips any hallucinated citation markers not present in `source_map` and returns a structured `RAGResponse`.
5. **Serving & Evaluation (`app/api/`, `app/evaluation/`, `app/frontend/`)**
   - `app/api/dependencies.py` initializes shared pipeline services once via FastAPI `lifespan`.
   - `app/evaluation/` runs end-to-end benchmarks against `app/data/evaluation_dataset.json` and writes `evaluation_report.json`.

---

## Tech Stack

| Layer | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language & Runtime** | Python `>= 3.11`, `uv` | Dependency management and execution |
| **Web Framework & Server** | FastAPI, Uvicorn, `python-multipart` | REST API, lifespan management, static UI serving, file uploads |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript | Interactive dashboard (Overview, Documents, Chat, Evaluation Lab) |
| **Data Validation & Config** | Pydantic v2, `pydantic-settings` | Schemas (`document`, `embedding`, `rag`, `dataset`) and `.env` config |
| **Document Parsing & Splitting** | PyMuPDF (`pymupdf`), `python-docx`, `langchain-text-splitters`, `langchain-core` | PDF/DOCX/TXT extraction and recursive text splitting |
| **Embeddings & Reranking** | `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) | Bi-encoder embeddings (384-d) and cross-encoder reranking |
| **Vector Database** | Qdrant (`qdrant-client`, Docker `qdrant/qdrant:latest`) | Dense vector storage, metadata payload filtering, cosine search |
| **Lexical Search** | `rank-bm25` (`BM25Okapi`) | Sparse keyword scoring for hybrid RRF retrieval |
| **LLM Inference** | Groq Python SDK (`groq`) | Primary (`openai/gpt-oss-120b`) & fallback (`openai/gpt-oss-20b`) generation + eval judge |
| **Testing** | `pytest` | Unit tests for chunking, Qdrant store, retrieval, generation, and evaluation |

---

## Project Structure

```text
enterprise-rag-intelligence/
├── app/
│   ├── api/
│   │   ├── main.py                  # FastAPI app, lifespan hook, router & static frontend mount
│   │   ├── dependencies.py          # Shared AppServices initialization & dependency injection
│   │   └── routes/
│   │       ├── health.py            # GET /api/health
│   │       ├── documents.py         # POST /api/documents/upload, GET /api/documents/
│   │       ├── chat.py              # POST /api/chat/
│   │       └── evaluation.py        # POST /api/evaluation/run, GET /api/evaluation/report
│   ├── data/
│   │   ├── evaluation_dataset.json  # Ground-truth Q&A and relevant chunk IDs
│   │   └── raw/                     # Sample documents and uploaded files
│   ├── embeddings/
│   │   └── encoder.py               # SentenceTransformer EmbeddingService
│   ├── evaluation/
│   │   ├── dataset.py               # EvaluationDataset & EvaluationSample schemas/loader
│   │   ├── retrieval_metrics.py     # precision@k, recall@k, MRR, hit_rate@k, NDCG@k
│   │   ├── generation_metrics.py    # LLM-as-a-judge GenerationEvaluator
│   │   └── evaluator.py             # RAGEvaluator & JSON report persistence
│   ├── frontend/
│   │   ├── index.html               # Workspace UI layout
│   │   ├── css/style.css            # Application styling
│   │   └── js/app.js                # Frontend API integration & UI state
│   ├── generation/
│   │   ├── context_builder.py       # Formats [S1]..[Sn] blocks and Citation source_map
│   │   ├── prompt_builder.py        # Grounded QA system & user prompts
│   │   ├── llm.py                   # GroqSettings & GroqLLM with fallback and retry logic
│   │   └── generator.py             # RAGGenerator orchestrating retrieval -> LLM -> citations
│   ├── ingestion/
│   │   ├── parser.py                # PDF, DOCX, TXT extraction & SHA-256 IDs
│   │   ├── cleaner.py               # Text normalization
│   │   ├── chunker.py               # Page-aware recursive chunking with uuid5 IDs
│   │   └── pipeline.py              # ingest_document() orchestrator
│   ├── retrieval/
│   │   ├── dense.py                 # Qdrant vector retriever
│   │   ├── sparse.py                # In-memory BM25Okapi retriever over Qdrant payloads
│   │   ├── hybrid.py                # Reciprocal Rank Fusion (RRF) combiner
│   │   └── rerank.py                # CrossEncoder reranker
│   ├── schemas/
│   │   ├── document.py              # DocumentPage, ParsedDocument, DocumentChunk
│   │   ├── embedding.py             # EmbeddedChunk
│   │   └── rag.py                   # Citation, RAGResponse
│   ├── tests/
│   │   ├── test_chunker.py
│   │   ├── test_qdrant_store.py
│   │   ├── test_retrieval.py
│   │   ├── test_generation.py
│   │   └── test_evaluation.py
│   └── vectorstore/
│       └── qdrant_store.py          # Qdrant collection management, upsert, filtered search
├── src/enterprise_rag_intelligence/ # Package entry point
├── docker-compose.yml               # Local Qdrant service (ports 6333/6334)
├── run_ingestion.py                 # Ingestion smoke script
├── run_embedding_validation.py      # Embedding generation & similarity check
├── run_qdrant_demo.py               # End-to-end Qdrant indexing & search demo
├── run_retrieval_demo.py            # Dense vs. Sparse vs. Hybrid + Rerank demo
├── run_rag_demo.py                  # Interactive/sample RAG Q&A demo
├── run_evaluation.py                # CLI runner for RAG evaluation
├── evaluation_report.json           # Latest saved evaluation output
├── pyproject.toml                   # Project metadata & dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python** `3.11+`
- **[uv](https://docs.astral.sh/uv/)** package manager
- **Docker & Docker Compose** (for running Qdrant locally)
- **Groq API Key** (for LLM generation and evaluation judging)

### 1. Clone and install dependencies

```bash
git clone <YOUR_REPOSITORY_URL>
cd enterprise-rag-intelligence
uv sync
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional: override the default primary model (defaults to openai/gpt-oss-120b)
GROQ_MODEL=openai/gpt-oss-120b
```

### 3. Start Qdrant

```bash
docker compose up -d
```

Qdrant will be available at `http://localhost:6333` with persistent data stored in `./qdrant_storage`.

---

## Usage

### Web Application & API

Start the FastAPI server (which also serves the web UI at `/`):

```bash
uv run uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

- **Web UI**: `http://localhost:8000`
- **Interactive API Docs (Swagger)**: `http://localhost:8000/docs`

> **Note:** On startup, `SentenceTransformer` (`all-MiniLM-L6-v2`) and `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) are loaded into memory and the BM25 index is built from Qdrant.

### CLI & Demo Scripts

Run individual pipeline stages directly from the command line:

```bash
# 1. Test document parsing & chunking
uv run python run_ingestion.py

# 2. Validate embedding dimensions & similarity behavior
uv run python run_embedding_validation.py

# 3. Index a sample document into Qdrant and test vector search
uv run python run_qdrant_demo.py

# 4. Compare dense, sparse, hybrid (RRF), and cross-encoder reranked retrieval
uv run python run_retrieval_demo.py

# 5. Run end-to-end RAG question answering
uv run python run_rag_demo.py

# 6. Run the full evaluation suite
uv run python run_evaluation.py --k 5 --output evaluation_report.json
```

### Running Tests

```bash
uv run pytest
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `POST` | `/api/documents/upload` | Upload and index a `.pdf`, `.docx`, or `.txt` file (max 20 MB) |
| `GET` | `/api/documents/` | List all indexed documents and their chunk counts |
| `POST` | `/api/chat/` | Ask a question (optionally scoped to a `document_id`) |
| `POST` | `/api/evaluation/run` | Execute evaluation against `evaluation_dataset.json` and save report |
| `GET` | `/api/evaluation/report` | Fetch the latest saved `evaluation_report.json` |

**Example chat request:**

```bash
curl -X POST http://localhost:8000/api/chat/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What limitations of the study did the author acknowledge?", "document_id": null}'
```

---

## Evaluation Framework

The evaluation module (`app/evaluation/`) measures both retrieval and generation quality across answerable and unanswerable queries defined in `app/data/evaluation_dataset.json`:

- **Retrieval Metrics** (`retrieval_metrics.py`, computed on answerable samples at `k=5`):
  - `precision@k`, `recall@k`, `mrr` (Mean Reciprocal Rank), `hit_rate@k`, `ndcg@k`
- **Generation Metrics** (`generation_metrics.py`, scored `0.0–1.0` by LLM judge):
  - `faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`
- **System Metrics** (`evaluator.py`):
  - `correct_abstention_rate` (fraction of unanswerable questions triggering `insufficient_context=True`)
  - `average_retrieval_latency_seconds` and `average_end_to_end_latency_seconds`

Reports are saved to `evaluation_report.json` and can be inspected either via `GET /api/evaluation/report` or in the **Evaluation Lab** tab of the web UI.

---

## Author

**Rishabh Kaushik**
