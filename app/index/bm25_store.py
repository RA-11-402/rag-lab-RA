import math
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from app.ingestion.metadata import Chunk
from app.core.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.avg_len = 0.0
        self.docs: List[dict] = []
        self.term_freqs: List[Dict[str, int]] = []

    def build(self, chunks: List[Chunk]) -> None:
        self.docs = [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        self.term_freqs = []
        self.doc_freqs = {}
        self.doc_lens = []

        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avg_len = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def save(self, out_dir: str) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "bm25.pkl").open("wb") as f:
            pickle.dump(self.__dict__, f)

    def load(self, out_dir: str) -> None:
        with Path(out_dir, "bm25.pkl").open("rb") as f:
            data = pickle.load(f)
        self.__dict__.update(data)

    def _idf(self, term: str, total_docs: int) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log(1 + (total_docs - df + 0.5) / (df + 0.5))

    def query(self, text: str, k: int) -> List[Tuple[dict, float]]:
        if not self.docs:
            return []
        query_terms = tokenize(text)
        total_docs = len(self.docs)
        scores = [0.0 for _ in range(total_docs)]
        for term in query_terms:
            idf = self._idf(term, total_docs)
            for i, tf in enumerate(self.term_freqs):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * (self.doc_lens[i] / self.avg_len))
                scores[i] += idf * (freq * (self.k1 + 1)) / denom
        top_idx = sorted(range(total_docs), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.docs[i], float(scores[i])) for i in top_idx]
