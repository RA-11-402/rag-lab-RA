from typing import List

INSUFFICIENT_EVIDENCE_MSG = "Insufficient evidence in the indexed documents."


def insufficient_evidence() -> str:
    return INSUFFICIENT_EVIDENCE_MSG


def has_citation(sentence: str) -> bool:
    return "[" in sentence and "]" in sentence


def enforce_citations(sentences: List[str]) -> List[str]:
    return [s for s in sentences if has_citation(s)]
