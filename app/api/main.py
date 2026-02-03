from fastapi import FastAPI

from app.api.routes_eval import router as eval_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_query import router as query_router
from app.api.routes_runs import router as runs_router

app = FastAPI(title="RAG Lab API")

app.include_router(ingest_router, tags=["ingest"])
app.include_router(query_router, tags=["query"])
app.include_router(eval_router, tags=["eval"])
app.include_router(runs_router, tags=["runs"])
