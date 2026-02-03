import argparse
import json

from app.core.config import load_config, set_seed
from app.ingestion.pipeline import ingest_and_index
from app.rag_pipeline import RagPipeline
from app.eval.runner import run_eval
from app.registry.runs import list_runs, load_run


def cmd_ingest(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    set_seed(config["seed"])
    stats = ingest_and_index(args.data_dir, args.out_dir, config)
    print(json.dumps({"status": "ok", **stats}, indent=2))


def cmd_query(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    set_seed(config["seed"])
    pipeline = RagPipeline(config=config, index_dir=args.index_dir)
    if args.top_k:
        config["retrieval"]["k"] = args.top_k
    result = pipeline.query(args.question, filters=config["retrieval"].get("filters"))
    print(json.dumps(result, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    report = run_eval(args.config, args.evalset, args.index_dir)
    print(json.dumps(report, indent=2))


def cmd_list_runs(args: argparse.Namespace) -> None:
    runs = list_runs()
    print(json.dumps(runs, indent=2))


def cmd_show_run(args: argparse.Namespace) -> None:
    run = load_run(args.run_id)
    print(json.dumps(run, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag_eval_cli")
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help="Ingest and index a corpus")
    ingest.add_argument("--data-dir", required=True)
    ingest.add_argument("--out-dir", default="data/processed")
    ingest.add_argument("--config", default=None)
    ingest.set_defaults(func=cmd_ingest)

    query = sub.add_parser("query", help="Query the index")
    query.add_argument("--question", required=True)
    query.add_argument("--config", default=None)
    query.add_argument("--index-dir", default="data/processed")
    query.add_argument("--top-k", type=int, default=None)
    query.set_defaults(func=cmd_query)

    eval_cmd = sub.add_parser("eval", help="Run evaluation")
    eval_cmd.add_argument("--config", required=True)
    eval_cmd.add_argument("--evalset", required=True)
    eval_cmd.add_argument("--index-dir", default="data/processed")
    eval_cmd.set_defaults(func=cmd_eval)

    list_cmd = sub.add_parser("list-runs", help="List runs")
    list_cmd.set_defaults(func=cmd_list_runs)

    show = sub.add_parser("show-run", help="Show run details")
    show.add_argument("--run-id", required=True)
    show.set_defaults(func=cmd_show_run)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
