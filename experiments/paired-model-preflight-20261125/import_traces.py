"""Import the evaluator's observed task spans into a local MLflow trace store."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import SpanType


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    db = args.db.resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    client = MlflowClient()
    name = "gemma4-paired-model-preflight"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (experiment.experiment_id if experiment else client.create_experiment(
        name, artifact_location=(db.parent / "mlflow-artifacts").as_uri()))
    imported = 0
    for path in args.results:
        manifest = json.loads(path.with_name("run_meta.json").read_text())
        settings = manifest["settings"]
        with path.open(newline="") as handle:
            records = list(csv.DictReader(handle))
        if [row["instance_id"] for row in records] != manifest["completed_task_ids"]:
            raise ValueError(f"Task IDs in the CSV and manifest disagree in {path}")
        for row in records:
            key = f"{row['run_id']}:{row['instance_id']}"
            if client.search_traces(locations=[experiment_id],
                                    filter_string=f"tags.`gemma_task_key` = '{key}'",
                                    max_results=1, include_spans=False):
                continue
            start, end = int(row["start_ns"]), int(row["end_ns"])
            phase_start = int(row["phase1_start_ns"]) if row["phase1_start_ns"] else None
            phase_end = int(row["phase1_end_ns"]) if row["phase1_end_ns"] else None
            if start > end or (phase_start is not None and not start <= phase_start <= phase_end <= end):
                raise ValueError(f"Invalid span timing for {key}")
            outputs = {"resolved": row["resolved"] == "True", "status": row["status"],
                       "phase1_s": float(row["phase1_s"]) if row["phase1_s"] else None,
                       "wall_clock_s": float(row["wall_clock_s"]),
                       "patch_chars": int(row["patch_chars"]), "error": row["error"] or None}
            for field in ("tool_calls", "llm_calls", "total_tokens", "test_exit_code"):
                outputs[field] = int(row[field]) if row[field] else None
            root = client.start_trace(
                "evaluate_repair", SpanType.CHAIN, start_time_ns=start,
                experiment_id=experiment_id,
                tags={"gemma_task_key": key, "gemma_arm": row["repeat_id"]},
                inputs={"task_id": row["instance_id"], "repo": row["repo"],
                        "model": settings["model_name"], "budgets": settings["budgets"],
                        "task_ids_sha256": row["task_ids_sha256"]},
                attributes={"trace_source": "recorded Kaggle evaluator timestamps"})
            if phase_start is not None:
                phase = client.start_span(
                    "sandbox_and_agent", root.trace_id, root.span_id, SpanType.AGENT,
                    start_time_ns=phase_start, inputs={"task_id": row["instance_id"]})
                client.end_span(root.trace_id, phase.span_id, end_time_ns=phase_end,
                                outputs={key: outputs[key] for key in
                                         ("tool_calls", "llm_calls", "phase1_s", "patch_chars")})
            client.end_trace(root.trace_id, end_time_ns=end, outputs=outputs,
                             status="ERROR" if row["error"] else "OK")
            imported += 1
    mlflow.flush_trace_async_logging()
    traces = client.search_traces(locations=[experiment_id], max_results=100, include_spans=False)
    print(f"Imported {imported} traces; {len(traces)} in {db}")


if __name__ == "__main__":
    main()
