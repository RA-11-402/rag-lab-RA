from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    metadata: Dict[str, Any]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any]


def build_doc_id(path: str) -> str:
    stem = Path(path).stem
    return stem.replace(" ", "_")


def file_metadata(path: str) -> Dict[str, Any]:
    p = Path(path)
    try:
        mtime = datetime.fromtimestamp(p.stat().st_mtime).isoformat()
    except FileNotFoundError:
        mtime = None
    return {
        "source": str(p),
        "date": mtime,
        "section": None,
    }


def build_chunks(doc: Document, chunk_texts: List[str]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for i, text in enumerate(chunk_texts):
        chunk_id = f"{doc.doc_id}::chunk_{i:04d}"
        meta = {
            **doc.metadata,
            "doc_id": doc.doc_id,
            "chunk_id": chunk_id,
        }
        chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc.doc_id, text=text, metadata=meta))
    return chunks
