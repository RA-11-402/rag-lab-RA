from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    path: str = Field(..., description="Path to a file or directory to ingest")
    config_path: Optional[str] = None
    out_dir: str = "data/processed"


class QueryRequest(BaseModel):
    question: str
    config_path: Optional[str] = None
    index_dir: str = "data/processed"
    filters: Dict[str, Any] = Field(default_factory=dict)
    top_k: Optional[int] = None


class EvalRequest(BaseModel):
    config_path: str
    evalset_path: str
    index_dir: str = "data/processed"


class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    retrieved: List[Dict[str, Any]]
    timings: Dict[str, Any]
    usage: Dict[str, Any]
