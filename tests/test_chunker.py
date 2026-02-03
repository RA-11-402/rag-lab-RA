from app.ingestion.chunker import chunk_text


def test_chunk_overlap():
    text = " ".join([f"w{i}" for i in range(60)])
    chunks = chunk_text(text, size=20, overlap=5)
    assert len(chunks) > 1
    first = chunks[0].split()
    second = chunks[1].split()
    assert first[-5:] == second[:5]
