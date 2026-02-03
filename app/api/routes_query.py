from fastapi import APIRouter

from app.core.config import load_config, set_seed
from app.core.models import QueryRequest, QueryResponse
from app.rag_pipeline import RagPipeline

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    config = load_config(request.config_path)
    set_seed(config["seed"])
    if request.top_k:
        config["retrieval"]["k"] = request.top_k
    pipeline = RagPipeline(config=config, index_dir=request.index_dir)
    result = pipeline.query(request.question, filters=request.filters)
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "retrieved": result["retrieved_chunks"],
        "timings": result["timings"],
        "usage": result["usage"],
    }
