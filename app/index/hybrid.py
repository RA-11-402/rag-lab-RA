from typing import Dict, List, Tuple


def _min_max(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    min_v = min(values)
    max_v = max(values)
    if max_v - min_v == 0:
        return {k: 0.0 for k in scores}
    return {k: (v - min_v) / (max_v - min_v) for k, v in scores.items()}


def combine_scores(
    vector_scores: Dict[str, float],
    bm25_scores: Dict[str, float],
    bm25_weight: float,
    vector_weight: float,
) -> Dict[str, float]:
    v_scaled = _min_max(vector_scores)
    b_scaled = _min_max(bm25_scores)
    combined = {}
    keys = set(v_scaled) | set(b_scaled)
    for key in keys:
        combined[key] = vector_weight * v_scaled.get(key, 0.0) + bm25_weight * b_scaled.get(key, 0.0)
    return combined
