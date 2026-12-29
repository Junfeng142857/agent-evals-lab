"""Local MLflow tracking for E1. Only --live permits model API traffic."""
import argparse
import csv
import getpass
from itertools import product
import os
from pathlib import Path
import sys

os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

import httpx
import mlflow
from e1_agent import AgentLimit, E1_RUBRIC, GOLD, MAX_TOKENS, MAX_TURNS, MODEL, run_trial
from e1_model import make_model


def credentials():
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass("Mistral API key (hidden, not saved): ").strip()
    if not key:
        raise SystemExit("Supply MISTRAL_API_KEY locally or run without --live.")
    return key


def run_batch(model, suite, repeats, mode):
    quarters = ["2025-Q2"] if suite == "smoke" else list(GOLD)
    planned = len(quarters) * repeats * 2
    print(f"E1 {mode} | {planned} trials | at most {planned * MAX_TURNS} model calls")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(f"E1 - Filing research ({mode})")
    mlflow.langchain.autolog(log_traces=True)

    @mlflow.trace(name="filing_task_e1")
    def trial(quarter, timeout_once, repeat):
        return run_trial(model, quarter, timeout_once)

    columns = ["case", "repeat", "execution", "overall", "margin", "source",
               "model_calls", "tool_calls", "input_tokens", "output_tokens", "ms",
               *E1_RUBRIC, "error", "trace_id"]
    rows = []
    with mlflow.start_run(run_name=f"{mode}-{suite}") as run:
        mlflow.log_params(dict(mode=mode, model=MODEL if mode == "live" else "mock",
                               suite=suite, repeats=repeats, temperature=0,
                               max_turns=MAX_TURNS, max_tokens=MAX_TOKENS, planned=planned))
        output = Path("results") / f"e1-{mode}-{run.info.run_id}.csv"
        output.parent.mkdir(exist_ok=True)
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            trials = product(quarters, range(1, repeats + 1), (False, True))
            for quarter, repeat, timeout in trials:
                case = quarter + ("-timeout" if timeout else "-clean")
                row = dict(case=case, repeat=repeat, execution="OK", overall=False)
                try:
                    result = trial(quarter, timeout, repeat)
                except AgentLimit as exc:
                    row.update(execution="STOPPED", error=str(exc))
                except httpx.HTTPError as exc:
                    code = getattr(getattr(exc, "response", None), "status_code", "")
                    row.update(execution="API_ERROR", error=f"{type(exc).__name__} {code}")
                else:
                    row.update(result["answer"], **result["scores"])
                    for key in ("overall", "model_calls", "tool_calls",
                                "input_tokens", "output_tokens", "ms"):
                        row[key] = result[key]
                row["trace_id"] = tid = mlflow.get_last_active_trace_id()
                for name, reason in E1_RUBRIC.items():
                    if row.get(name) is not None:
                        mlflow.log_feedback(trace_id=tid, name=name,
                                            value=row[name], rationale=reason)
                mlflow.log_feedback(trace_id=tid, name="overall", value=row["overall"])
                rows.append(row)
                writer.writerow(row)
                f.flush()
                fails = [k for k in E1_RUBRIC if row.get(k) is False]
                detail = row.get("error") or ", ".join(fails) or "PASS"
                print(f"{case} #{repeat} | graph={row['execution']} | {detail}", flush=True)
                if row["execution"] == "API_ERROR":
                    break
        done = sum(row["execution"] == "OK" for row in rows)
        successes = sum(row["overall"] for row in rows)
        mlflow.log_metrics(dict(attempted=len(rows), graph_completed=done, task_passed=successes))
        mlflow.log_artifact(str(output))
        print(f"Attempted {len(rows)}/{planned} | graph OK {done}/{len(rows)} | "
              f"task PASS {successes}/{len(rows)}")
        print(output)
        if rows[-1]["execution"] == "API_ERROR":
            raise SystemExit("Stopped on a provider error. Check credentials, quota and network.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send synthetic cases to the paid Mistral API.")
    parser.add_argument("--suite", choices=["smoke", "dev"], default="smoke")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    key = credentials() if args.live else None
    run_batch(make_model(key), args.suite, args.repeats, "live" if args.live else "offline")
