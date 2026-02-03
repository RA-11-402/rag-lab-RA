from app.index.vector_store import VectorStore
from app.index.bm25_store import BM25Index
from app.retrieval.retriever import Retriever
from app.ingestion.metadata import Chunk


def test_retriever_basic():
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="alpha beta", metadata={"doc_id": "d1"}),
        Chunk(chunk_id="c2", doc_id="d2", text="gamma delta", metadata={"doc_id": "d2"}),
    ]
    vs = VectorStore(dim=64)
    vs.build(chunks)
    bm25 = BM25Index()
    bm25.build(chunks)

    retriever = Retriever(vs, bm25)
    results = retriever.retrieve("alpha", k=1, filters={}, hybrid_cfg={"enabled": False})
    assert results[0]["chunk_id"] == "c1"
