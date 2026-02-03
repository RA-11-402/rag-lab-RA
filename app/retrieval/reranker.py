from typing import Dict, List

from app.core.text import tokenize


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def rerank(question: str, chunks: List[Dict], top_n: int) -> List[Dict]:
    query_terms = set(tokenize(question))
    scored = []
    for chunk in chunks[:top_n]:
        terms = set(tokenize(chunk.get("text", "")))
        scored.append((chunk, _jaccard(query_terms, terms)))
    scored.sort(key=lambda x: x[1], reverse=True)
    reranked = [chunk for chunk, _ in scored] + chunks[top_n:]
    return reranked
