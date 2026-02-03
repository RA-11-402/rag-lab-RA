PYTHON ?= python
CONFIG ?= configs/baseline.yaml
EVALSET ?= evalset/eval.jsonl

.PHONY: install ingest eval serve ui up

install:
	$(PYTHON) -m pip install -r requirements.txt

ingest:
	$(PYTHON) rag_eval_cli ingest --data-dir data/raw --out-dir data/processed --config $(CONFIG)

eval:
	$(PYTHON) rag_eval_cli eval --config $(CONFIG) --evalset $(EVALSET)

serve:
	$(PYTHON) -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000

ui:
	$(PYTHON) -m streamlit run ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0

up:
	docker-compose up --build
