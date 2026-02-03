from typing import Dict, List, Tuple

from app.core.text import split_sentences, tokenize
from app.generation.grounding import enforce_citations, insufficient_evidence


def _score_sentence(sentence: str, query_terms: set, chunk_score: float) -> float:
    terms = set(tokenize(sentence))
    overlap = len(terms & query_terms)
    return overlap + (chunk_score * 0.1)


def answer_question(
    question: str,
    chunks: List[Dict],
    grounded_strict: bool,
    max_sentences: int,
) -> Dict[str, object]:
    query_terms = set(tokenize(question))
    candidates: List[Tuple[str, Dict, float]] = []

    for chunk in chunks:
        for sentence in split_sentences(chunk.get("text", "")):
            if not sentence:
                continue
            score = _score_sentence(sentence, query_terms, float(chunk.get("score", 0.0)))
            if score > 0:
                candidates.append((sentence, chunk, score))

    candidates.sort(key=lambda x: x[2], reverse=True)
    selected = candidates[:max_sentences]

    if not selected and grounded_strict:
        return {
            "answer": insufficient_evidence(),
            "citations": _build_citations(chunks),
            "sentences": [],
        }

    sentences = []
    for sentence, chunk, _ in selected:
        sentences.append(f"{sentence} [{chunk['chunk_id']}]")

    sentences = enforce_citations(sentences)
    answer_text = " ".join(sentences) if sentences else insufficient_evidence()

    return {
        "answer": answer_text,
        "citations": _build_citations(chunks),
        "sentences": sentences,
    }


def _build_citations(chunks: List[Dict]) -> List[Dict]:
    seen = set()
    citations = []
    for chunk in chunks:
        cid = chunk.get("chunk_id")
        if cid in seen:
            continue
        seen.add(cid)
        citations.append(
            {
                "chunk_id": cid,
                "doc_id": chunk.get("doc_id"),
                "source": chunk.get("metadata", {}).get("source"),
                "score": chunk.get("score"),
            }
        )
    return citations
