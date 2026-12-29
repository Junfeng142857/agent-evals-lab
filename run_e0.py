"""Run ten controlled trials and store one local MLflow trace per trial."""
import os
os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

import csv
from pathlib import Path
import mlflow

from agent import CASES, run_agent
from graders import RUBRIC, grade, passed


@mlflow.trace(name="filing_task")
def trial(case):
    observed = run_agent(case)
    scores = grade(observed)
    return {"answer": observed["answer"], "audit": observed["audit"], "files": observed["files"],
            "elapsed_ms": observed["elapsed_ms"], "scores": scores}


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("E0 - Filing research")
    mlflow.langchain.autolog(log_traces=True)
    rows = []
    with mlflow.start_run(run_name="scripted-controls"):
        for case in CASES:
            result = trial(case)
            tid = mlflow.get_last_active_trace_id()
            scores = result["scores"]
            for key, value in scores.items():
                if value is not None:
                    mlflow.log_feedback(trace_id=tid, name=key, value=value, rationale=RUBRIC[key])
            success = passed(scores)
            mlflow.log_feedback(trace_id=tid, name="overall", value=success)
            failed = [name for name, ok in scores.items() if ok is False]
            print(f"{case:22} {'PASS' if success else 'FAIL':5}  {', '.join(failed)}")
            rows.append({"case": case, **scores, "overall": success, "ms": result["elapsed_ms"],
                         "calls": len(result["audit"]), "trace_id": tid})
        mlflow.log_metrics({f"{key}_passed": sum(r[key] is True for r in rows)
                            for key in ("overall", "numeric")})
        Path("results").mkdir(exist_ok=True)
        with open("results/e0.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        mlflow.log_artifact("results/e0.csv")
    print("Expected controls: 9/10 numeric, 2/10 all applicable checks. See results/e0.csv.")


if __name__ == "__main__":
    main()
