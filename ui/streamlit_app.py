import json
from pathlib import Path
from typing import Dict

import streamlit as st

from app.core.config import load_config, set_seed
from app.rag_pipeline import RagPipeline
from app.registry.runs import list_runs

st.set_page_config(page_title="RAG Lab", layout="wide")

st.title("RAG Lab Dashboard")

runs = list_runs()
run_ids = [r["run_id"] for r in runs]


tab_runs, tab_compare, tab_query = st.tabs(["Runs", "Compare", "Query"])

with tab_runs:
    st.subheader("Run History")
    if not run_ids:
        st.info("No runs found. Run `make eval` to generate reports.")
    else:
        selected = st.selectbox("Select run", run_ids)
        run = next(r for r in runs if r["run_id"] == selected)
        st.json(run.get("report", {}))

with tab_compare:
    st.subheader("Compare Runs")
    if len(run_ids) < 2:
        st.info("Need at least two runs to compare.")
    else:
        a = st.selectbox("Run A", run_ids, index=0)
        b = st.selectbox("Run B", run_ids, index=1)
        run_a = next(r for r in runs if r["run_id"] == a)
        run_b = next(r for r in runs if r["run_id"] == b)
        metrics_a = run_a.get("report", {}).get("metrics", {})
        metrics_b = run_b.get("report", {}).get("metrics", {})
        diff = {k: metrics_b.get(k, 0) - metrics_a.get(k, 0) for k in set(metrics_a) | set(metrics_b)}
        st.write("Delta (B - A)")
        st.json(diff)

with tab_query:
    st.subheader("Query")
    question = st.text_input("Question")
    config_path = st.text_input("Config path", value="configs/baseline.yaml")
    index_dir = st.text_input("Index dir", value="data/processed")

    if st.button("Run query") and question:
        config = load_config(config_path)
        set_seed(config["seed"])
        pipeline = RagPipeline(config=config, index_dir=index_dir)
        result = pipeline.query(question, filters=config["retrieval"].get("filters"))
        st.write("Answer")
        st.write(result["answer"])
        st.write("Citations")
        st.json(result["citations"])
        st.write("Retrieved Chunks")
        st.json(result["retrieved_chunks"])
