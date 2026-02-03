# Evaluation Methodology

## Dataset
Each line in `evalset/eval.jsonl` is a question with optional evidence constraints and a reference answer. See `evalset/schema.md` for details.

## Retrieval Metrics
- Recall@k: fraction of questions where at least one retrieved chunk matches the expected evidence.
- Precision@k: fraction of retrieved chunks that match expected evidence doc_ids.

Evidence matching uses:
- `doc_id` equality
- Optional `must_contain` term checks within chunk text

## Generation Metrics (Proxies)
- Citation coverage: percent of answer sentences that include at least one citation.
- Unsupported claim rate: percent of answer sentences with no term overlap with retrieved evidence.
- Optional exact match and token F1 against `reference_answer`.

## System Metrics
- Retrieval latency
- Generation latency
- Approximate token counts and cost estimates

## Grounding Policy
In strict mode, the system refuses to answer if no evidence supports the response. It returns an "Insufficient evidence" message and still includes top citations for debugging.
