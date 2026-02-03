import statistics
from typing import Dict, List

from app.core.config import load_config, set_seed
from app.eval.dataset import load_evalset
from app.eval.metrics_generation import generation_metrics
from app.eval.metrics_retrieval import retrieval_metrics
from app.rag_pipeline import RagPipeline
from app.registry.runs import save_run


def _aggregate(values: List[float]) -> float:
    return round(sum(values) / max(1, len(values)), 6)


def run_eval(config_path: str, evalset_path: str, index_dir: str) -> Dict[str, object]:
    config = load_config(config_path)
    set_seed(config["seed"])

    eval_items = load_evalset(evalset_path)
    pipeline = RagPipeline(config=config, index_dir=index_dir)

    per_question = []
    retrieval_recall = []
    retrieval_precision = []
    citation_cov = []
    unsupported_rate = []
    exact_match_scores = []
    token_f1_scores = []
    latencies = []
    costs = []

    for item in eval_items:
        question = item["question"]
        expected_evidence = item.get("expected_evidence") or []
        reference = item.get("reference_answer")

        result = pipeline.query(question, filters=config["retrieval"].get("filters"))
        retrieved = result["retrieved_chunks"]

        r_metrics = retrieval_metrics(retrieved, expected_evidence)
        g_metrics = generation_metrics(
            result["answer"],
            [c.get("text", "") for c in retrieved],
            reference,
        )

        retrieval_recall.append(r_metrics["recall@k"])
        retrieval_precision.append(r_metrics["precision@k"])
        citation_cov.append(g_metrics["citation_coverage"])
        unsupported_rate.append(g_metrics["unsupported_claim_rate"])
        exact_match_scores.append(g_metrics["exact_match"])
        token_f1_scores.append(g_metrics["token_f1"])
        latencies.append(result["timings"]["total_ms"])
        costs.append(result["usage"].get("cost_estimate_usd", 0.0))

        per_question.append(
            {
                "id": item.get("id"),
                "question": question,
                "answer": result["answer"],
                "citations": result["citations"],
                "retrieved": retrieved,
                "metrics": {**r_metrics, **g_metrics},
                "timings": result["timings"],
            }
        )

    if len(latencies) >= 2:
        p95 = round(statistics.quantiles(latencies, n=20)[-1], 3)
    elif latencies:
        p95 = round(max(latencies), 3)
    else:
        p95 = 0.0

    report = {
        "config_path": config_path,
        "evalset_path": evalset_path,
        "count": len(eval_items),
        "metrics": {
            "recall@k": _aggregate(retrieval_recall),
            "precision@k": _aggregate(retrieval_precision),
            "citation_coverage": _aggregate(citation_cov),
            "unsupported_claim_rate": _aggregate(unsupported_rate),
            "exact_match": _aggregate(exact_match_scores),
            "token_f1": _aggregate(token_f1_scores),
            "p95_latency_ms": p95,
            "avg_cost_estimate_usd": _aggregate(costs),
        },
    }

    run_id = save_run(report, per_question, config)
    report["run_id"] = run_id
    return report
