import re
from typing import Iterable, List

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def estimate_tokens(text: str) -> int:
    # Rough heuristic: 4 chars per token
    return max(1, int(len(text) / 4)) if text else 0


def unique_terms(texts: Iterable[str]) -> set:
    terms = set()
    for text in texts:
        terms.update(tokenize(text))
    return terms
