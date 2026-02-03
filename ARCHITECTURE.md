# Architecture

## Overview
RAG Lab is organized around four layers:
- Ingestion and chunking
- Indexing and retrieval
- Answer generation and grounding
- Evaluation and run registry

## Data Flow
1. Ingestion loads files from `data/raw/`, cleans text, and chunks it with metadata.
2. Indexing builds a vector index and optional BM25 index in `data/processed/`.
3. Retrieval queries the vector or hybrid index and returns top-k chunks.
4. Generation builds a grounded answer with citations and optional strict mode.
5. Evaluation runs a dataset through the pipeline and stores artifacts in `runs/<run_id>/`.

## Key Modules
- `app/ingestion/`: loaders, cleaning, chunking, and metadata.
- `app/index/`: vector index, BM25 index, and hybrid scoring.
- `app/retrieval/`: retriever and optional reranker.
- `app/generation/`: prompt templates, answerer, and grounding checks.
- `app/eval/`: dataset loader, metrics, and eval runner.
- `app/registry/`: run tracking and artifact storage.

## Storage
- `data/processed/` stores chunk data and indexes.
- `runs/` stores run configs, metrics, and per-question outputs.
