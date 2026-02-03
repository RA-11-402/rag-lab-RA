from fastapi import APIRouter, HTTPException

from app.registry.runs import list_runs, load_run

router = APIRouter()


@router.get("/runs")
def runs():
    return list_runs()


@router.get("/runs/{run_id}")
def run_detail(run_id: str):
    try:
        return load_run(run_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
