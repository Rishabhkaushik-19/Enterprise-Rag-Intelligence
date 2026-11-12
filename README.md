# Enterprise RAG Intelligence

An enterprise-oriented Retrieval-Augmented Generation (RAG) platform designed to process, organize, and retrieve information from business documents.

## Overview

Enterprise RAG Intelligence aims to provide a reliable document intelligence pipeline for working with unstructured business documents.

The project focuses on document ingestion, text extraction, cleaning, metadata preservation, and intelligent chunking as the foundation for accurate retrieval.

## Current Features

- PDF document parsing using PyMuPDF
- DOCX document parsing
- Text cleaning and normalization
- Page-aware document chunking
- Pydantic-based document schemas
- Ingestion pipeline
- Unit tests for chunking

## Technology Stack

- Python 3.11+
- FastAPI
- Pydantic
- PyMuPDF
- LangChain Text Splitters
- pytest
- uv

## Project Structure

```text
enterprise-rag-intelligence/
├── app/
│   ├── ingestion/
│   │   ├── parser.py
│   │   ├── cleaner.py
│   │   ├── chunker.py
│   │   └── pipeline.py
│   ├── schemas/
│   │   └── document.py
│   └── tests/
│       └── test_chunker.py
├── src/
│   └── enterprise_rag_intelligence/
├── run_ingestion.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd enterprise-rag-intelligence
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Run ingestion

```bash
uv run python run_ingestion.py
```

### 4. Run tests

```bash
uv run pytest
```

## Development Status

This project is under active development.

The initial focus is building a robust document ingestion and processing pipeline. Retrieval, indexing, evaluation, and additional intelligence capabilities will be developed in subsequent stages.

## Author

Rishabh Kaushik