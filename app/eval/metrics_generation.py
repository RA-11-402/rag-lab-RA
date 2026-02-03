from typing import Dict, List, Optional

from app.core.text import split_sentences, tokenize, unique_terms


def citation_coverage(answer_text: str) -> float:
    sentences = split_sentences(answer_text)
    if not sentences:
        return 0.0
    with_citation = [s for s in sentences if "[" in s and "]" in s]
    return len(with_citation) / len(sentences)


def unsupported_claim_rate(answer_text: str, evidence_texts: List[str]) -> float:
    sentences = split_sentences(answer_text)
    if not sentences:
        return 0.0
    evidence_terms = unique_terms(evidence_texts)
    unsupported = 0
    for sentence in sentences:
        terms = set(tokenize(sentence))
        if not terms & evidence_terms:
            unsupported += 1
    return unsupported / len(sentences)


def exact_match(answer_text: str, reference: Optional[str]) -> float:
    if not reference:
        return 0.0
    return 1.0 if answer_text.strip().lower() == reference.strip().lower() else 0.0


def token_f1(answer_text: str, reference: Optional[str]) -> float:
    if not reference:
        return 0.0
    pred = set(tokenize(answer_text))
    gold = set(tokenize(reference))
    if not pred or not gold:
        return 0.0
    overlap = len(pred & gold)
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def generation_metrics(answer_text: str, evidence_texts: List[str], reference: Optional[str]) -> Dict[str, float]:
    return {
        "citation_coverage": citation_coverage(answer_text),
        "unsupported_claim_rate": unsupported_claim_rate(answer_text, evidence_texts),
        "exact_match": exact_match(answer_text, reference),
        "token_f1": token_f1(answer_text, reference),
    }
