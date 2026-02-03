import copy
import random
from typing import Any, Dict

import numpy as np
import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "chunking": {"size": 300, "overlap": 50},
    "embeddings": {"model": "hash-384", "dim": 384},
    "retrieval": {"k": 5, "filters": {}},
    "hybrid": {"enabled": False, "bm25_weight": 0.5, "vector_weight": 0.5},
    "rerank": {"enabled": False, "top_n": 20},
    "answering": {"grounded_strict": True, "max_sentences": 4},
    "costs": {"input_per_1k": 0.0, "output_per_1k": 0.0},
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return copy.deepcopy(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return deep_merge(DEFAULT_CONFIG, data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
