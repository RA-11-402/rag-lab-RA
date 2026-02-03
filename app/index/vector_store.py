import json
import math
from pathlib import Path
from typing import List, Tuple
import hashlib

import numpy as np

from app.ingestion.metadata import Chunk
from app.core.text import tokenize


def _hash_token(token: str, dim: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


def embed_text(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec
    for token in tokens:
        idx = _hash_token(token, dim)
        vec[idx] += 1.0
    norm = math.sqrt(float(np.dot(vec, vec)))
    if norm > 0:
        vec /= norm
    return vec


class VectorStore:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.vectors: np.ndarray | None = None
        self.chunks: List[dict] = []

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        vectors = [embed_text(chunk.text, self.dim) for chunk in chunks]
        self.vectors = np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype=np.float32)

    def save(self, out_dir: str) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if self.vectors is None:
            raise ValueError("Vector store is empty")
        np.save(out_path / "vectors.npy", self.vectors)
        with (out_path / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk) + "\n")
        with (out_path / "vector_store.json").open("w", encoding="utf-8") as f:
            f.write(json.dumps({"dim": self.dim}))

    def load(self, out_dir: str) -> None:
        out_path = Path(out_dir)
        self.vectors = np.load(out_path / "vectors.npy")
        self.chunks = []
        with (out_path / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        meta_path = out_path / "vector_store.json"
        if meta_path.exists():
            self.dim = json.loads(meta_path.read_text(encoding="utf-8")).get("dim", self.dim)

    def query(self, text: str, k: int) -> List[Tuple[dict, float]]:
        if self.vectors is None:
            raise ValueError("Vector store not loaded")
        if len(self.chunks) == 0:
            return []
        qvec = embed_text(text, self.dim)
        scores = np.dot(self.vectors, qvec)
        top_idx = np.argsort(scores)[::-1][:k]
        results = [(self.chunks[i], float(scores[i])) for i in top_idx]
        return results
