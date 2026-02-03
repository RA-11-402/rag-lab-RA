from typing import Any, Dict, List

from app.index.bm25_store import BM25Index
from app.index.hybrid import combine_scores
from app.index.vector_store import VectorStore


def _apply_filters(chunks: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not filters:
        return chunks
    filtered = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        match = True
        for key, value in filters.items():
            if meta.get(key) != value:
                match = False
                break
        if match:
            filtered.append(chunk)
    return filtered


class Retriever:
    def __init__(self, vector_store: VectorStore, bm25: BM25Index | None = None) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25

    def retrieve(
        self,
        question: str,
        k: int,
        filters: Dict[str, Any] | None,
        hybrid_cfg: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        filters = filters or {}

        vector_results = self.vector_store.query(question, k=max(k, 50))
        vector_map = {c["chunk_id"]: score for c, score in vector_results}
        chunk_map = {c["chunk_id"]: c for c, _ in vector_results}

        if hybrid_cfg.get("enabled") and self.bm25 is not None:
            bm25_results = self.bm25.query(question, k=max(k, 50))
            bm25_map = {c["chunk_id"]: score for c, score in bm25_results}
            for c, _ in bm25_results:
                chunk_map.setdefault(c["chunk_id"], c)

            combined = combine_scores(
                vector_scores=vector_map,
                bm25_scores=bm25_map,
                bm25_weight=hybrid_cfg.get("bm25_weight", 0.5),
                vector_weight=hybrid_cfg.get("vector_weight", 0.5),
            )
            ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            chunks = [
                {**chunk_map[chunk_id], "score": score}
                for chunk_id, score in ranked
                if chunk_id in chunk_map
            ]
        else:
            chunks = [{**chunk, "score": score} for chunk, score in vector_results]

        chunks = _apply_filters(chunks, filters)
        return chunks[:k]
