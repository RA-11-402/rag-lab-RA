import json
from pathlib import Path
from typing import Dict, List

from app.ingestion.chunker import chunk_text
from app.ingestion.loaders import load_documents
from app.ingestion.metadata import Chunk, build_chunks
from app.index.vector_store import VectorStore
from app.index.bm25_store import BM25Index


def ingest_and_index(
    input_path: str,
    out_dir: str,
    config: Dict,
) -> Dict[str, int]:
    docs = load_documents(input_path)
    chunk_size = config["chunking"]["size"]
    overlap = config["chunking"]["overlap"]

    all_chunks: List[Chunk] = []
    for doc in docs:
        chunk_texts = chunk_text(doc.text, chunk_size, overlap)
        all_chunks.extend(build_chunks(doc, chunk_texts))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    chunks_file = out_path / "chunks.jsonl"
    with chunks_file.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            f.write(json.dumps(record) + "\n")

    vector_store = VectorStore(dim=config["embeddings"]["dim"])
    vector_store.build(all_chunks)
    vector_store.save(out_dir)

    bm25 = BM25Index()
    bm25.build(all_chunks)
    bm25.save(out_dir)

    return {"documents": len(docs), "chunks": len(all_chunks)}
