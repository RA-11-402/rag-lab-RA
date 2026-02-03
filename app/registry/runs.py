import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import yaml

RUNS_DIR = Path("runs")


def create_run_id() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}"


def save_run(report: Dict, per_question: List[Dict], config: Dict) -> str:
    run_id = create_run_id()
    run_path = RUNS_DIR / run_id
    run_path.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "created_at": datetime.utcnow().isoformat(),
        "count": report.get("count", 0),
    }
    (run_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    with (run_path / "questions.jsonl").open("w", encoding="utf-8") as f:
        for item in per_question:
            f.write(json.dumps(item) + "\n")

    return run_id


def list_runs() -> List[Dict]:
    if not RUNS_DIR.exists():
        return []
    runs = []
    for run_path in sorted(RUNS_DIR.iterdir()):
        if not run_path.is_dir():
            continue
        report_path = run_path / "report.json"
        meta_path = run_path / "meta.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        runs.append({"run_id": run_path.name, "meta": meta, "report": report})
    return runs


def load_run(run_id: str) -> Dict:
    run_path = RUNS_DIR / run_id
    if not run_path.exists():
        raise FileNotFoundError(run_id)
    report = json.loads((run_path / "report.json").read_text(encoding="utf-8"))
    meta = json.loads((run_path / "meta.json").read_text(encoding="utf-8"))
    return {"run_id": run_id, "meta": meta, "report": report}
