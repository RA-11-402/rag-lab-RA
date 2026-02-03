from app.generation.answerer import answer_question


def test_grounding_strict_insufficient():
    result = answer_question("question", [], grounded_strict=True, max_sentences=3)
    assert "Insufficient evidence" in result["answer"]
