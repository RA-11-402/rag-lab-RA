from typing import Dict, List


def _matches(chunk: Dict, evidence: Dict) -> bool:
    if chunk.get("doc_id") != evidence.get("doc_id"):
        return False
    must_contain = evidence.get("must_contain") or []
    text = (chunk.get("text") or "").lower()
    for term in must_contain:
        if term.lower() not in text:
            return False
    return True


def retrieval_metrics(retrieved_chunks: List[Dict], expected_evidence: List[Dict]) -> Dict[str, float]:
    if not expected_evidence:
        return {"recall@k": 0.0, "precision@k": 0.0}

    k = max(1, len(retrieved_chunks))
    matches = 0
    hit = 0
    for chunk in retrieved_chunks:
        if any(_matches(chunk, ev) for ev in expected_evidence):
            matches += 1

    if matches > 0:
        hit = 1

    precision = matches / k if k else 0.0
    recall = hit
    return {"recall@k": recall, "precision@k": precision}
