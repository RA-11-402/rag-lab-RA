from fastapi import APIRouter

from app.core.config import load_config, set_seed
from app.core.models import IngestRequest
from app.ingestion.pipeline import ingest_and_index

router = APIRouter()


@router.post("/ingest")
def ingest(request: IngestRequest):
    config = load_config(request.config_path)
    set_seed(config["seed"])
    stats = ingest_and_index(request.path, request.out_dir, config)
    return {"status": "ok", **stats}
