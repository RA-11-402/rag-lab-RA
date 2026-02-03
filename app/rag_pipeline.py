import time
from pathlib import Path
from typing import Any, Dict, List

from app.core.text import estimate_tokens
from app.index.vector_store import VectorStore
from app.index.bm25_store import BM25Index
from app.retrieval.retriever import Retriever
from app.retrieval.reranker import rerank
from app.generation.answerer import answer_question


class RagPipeline:
    def __init__(self, config: Dict[str, Any], index_dir: str = "data/processed") -> None:
        self.config = config
        self.index_dir = index_dir
        self.vector_store = VectorStore(dim=config["embeddings"]["dim"])
        self.vector_store.load(index_dir)

        bm25_path = Path(index_dir) / "bm25.pkl"
        self.bm25 = None
        if bm25_path.exists():
            self.bm25 = BM25Index()
            self.bm25.load(index_dir)

        self.retriever = Retriever(self.vector_store, self.bm25)

    def query(self, question: str, filters: Dict[str, Any] | None = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = self.config["retrieval"]["k"]
        hybrid_cfg = self.config.get("hybrid", {})

        retrieved = self.retriever.retrieve(question, k=k, filters=filters, hybrid_cfg=hybrid_cfg)
        if self.config.get("rerank", {}).get("enabled"):
            retrieved = rerank(question, retrieved, top_n=self.config["rerank"].get("top_n", 20))

        t1 = time.perf_counter()

        answer_data = answer_question(
            question,
            retrieved,
            grounded_strict=self.config["answering"]["grounded_strict"],
            max_sentences=self.config["answering"].get("max_sentences", 4),
        )

        t2 = time.perf_counter()

        retrieved_text = " ".join([c.get("text", "") for c in retrieved])
        tokens_in = estimate_tokens(question) + estimate_tokens(retrieved_text)
        tokens_out = estimate_tokens(answer_data["answer"])
        cost_cfg = self.config.get("costs", {})
        cost = (tokens_in / 1000) * cost_cfg.get("input_per_1k", 0.0) + (tokens_out / 1000) * cost_cfg.get("output_per_1k", 0.0)

        return {
            "answer": answer_data["answer"],
            "citations": answer_data["citations"],
            "retrieved_chunks": retrieved,
            "timings": {
                "retrieval_ms": round((t1 - t0) * 1000, 3),
                "generation_ms": round((t2 - t1) * 1000, 3),
                "total_ms": round((t2 - t0) * 1000, 3),
            },
            "usage": {"tokens_in": tokens_in, "tokens_out": tokens_out, "cost_estimate_usd": round(cost, 6)},
        }
