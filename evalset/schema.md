# Evalset Schema

Each line in `eval.jsonl` is a JSON object with the following fields:

- `id` (string, required): Unique question id.
- `question` (string, required): The user question.
- `expected_evidence` (array, optional): Evidence constraints used for retrieval metrics.
  - `doc_id` (string, required)
  - `must_contain` (array of strings, optional): Terms that must appear in at least one retrieved chunk from the doc.
- `reference_answer` (string, optional): Reference answer for optional exact/semantic match metrics.

Minimal example:

{
  "id": "q001",
  "question": "What ports are required for X?",
  "expected_evidence": [
    {"doc_id": "doc_vmware_aria_ops_guide", "must_contain": ["443", "8443"]}
  ],
  "reference_answer": "Ports 443 and 8443 are required for ..."
}
