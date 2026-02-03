# RAG Lab - Benchmarking Retrieval Strategies for Technical Docs

## Problem
People build RAG demos that answer questions but cannot prove quality or iterate. This project provides a reproducible harness to benchmark RAG configurations on a corpus with evaluation metrics and run comparisons.

## Core Features
- Ingestion: PDF, HTML, TXT to clean chunks with metadata.
- Indexing: vector index plus metadata store.
- Retrieval: vector search with optional hybrid (BM25 + vector) and metadata filters.
- Reranking: optional lightweight reranker stage.
- Answering: grounded answers with citations and strict insufficient evidence mode.
- Evaluation retrieval metrics: context precision and recall at k against labeled evidence.
- Evaluation generation proxies: citation coverage and unsupported claim rate.
- Evaluation system metrics: latency and token or cost estimates.
- Experiment runner: YAML configs, run registry, and comparisons.
- API: FastAPI endpoints for ingest, query, and eval.
- UI: Streamlit dashboard for run history and diffs.

## Success Criteria
- `make up` runs the stack.
- `make ingest` indexes a sample corpus.
- `make eval CONFIG=configs/baseline.yaml` produces `runs/<run_id>/report.json`.
- `make serve` exposes `/query` and `/runs`.

## Quickstart
1. Install dependencies.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Put PDFs, HTML, or TXT into `data/raw/`.
3. Run ingestion and indexing.

```
make ingest
```

4. Run evaluation.

```
make eval CONFIG=configs/baseline.yaml
```

5. Run API and UI.

```
make serve
```

## CLI
Run the CLI directly:

```
./rag_eval_cli ingest --data-dir data/raw --out-dir data/processed --config configs/baseline.yaml
./rag_eval_cli query --question "What is X?" --config configs/baseline.yaml
./rag_eval_cli eval --config configs/baseline.yaml --evalset evalset/eval.jsonl
```

## Project Layout
```
rag-lab/
  app/
    api/
    core/
    ingestion/
    index/
    retrieval/
    generation/
    eval/
    registry/
  ui/
    streamlit_app.py
  data/
    raw/
    processed/
  evalset/
    eval.jsonl
    schema.md
  configs/
    baseline.yaml
    hybrid.yaml
    rerank.yaml
  runs/
  tests/
  Dockerfile
  docker-compose.yml
  Makefile
  README.md
  ARCHITECTURE.md
  EVALUATION.md
  RESULTS.md
```

## Grounding Policy
Strict mode is enforced by default. If no evidence supports the answer, the system responds with:

```
Insufficient evidence in the indexed documents.
```

It still returns top retrieved citations so you can debug retrieval.

## Notes
- This scaffold uses a lightweight local embedding and reranker to stay dependency-light.
- Swap in stronger embeddings or rerankers by replacing `app/index/vector_store.py` and `app/retrieval/reranker.py`.
