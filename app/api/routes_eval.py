from fastapi import APIRouter

from app.core.models import EvalRequest
from app.eval.runner import run_eval

router = APIRouter()


@router.post("/eval")
def eval_run(request: EvalRequest):
    report = run_eval(request.config_path, request.evalset_path, request.index_dir)
    return report
