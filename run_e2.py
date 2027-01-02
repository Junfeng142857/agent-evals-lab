"""Run paired filing searches with one structured response per context."""
import argparse
from contextlib import closing
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import sqlite3
from statistics import mean
import subprocess
from time import perf_counter

# Reuse E1's hidden key prompt and local-only tracing configuration.
from run_e1 import credentials
import httpx
import mlflow

from e1_agent import MAX_TOKENS, MODEL
from e1_model import make_model
from e2_agent import build_graph, offline_completion
from e2_grading import GOLD, RUBRIC, grade
from e2_search import CASES, CORPUS, Index, question
from tracking import configure_tracking


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CORPUS.parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_trial(graph, case, k):
    state = {"request": question(case), "k": k}
    # Only the labelled control bypasses ranking. Never send the expected answer.
    if k is None:
        state["oracle_ids"] = GOLD[case].ids
    start = perf_counter()
    result = graph.invoke(state)
    elapsed = round(1000 * (perf_counter() - start), 2)
    scores, diagnosis = grade(case, result["hits"], result["raw"], k)
    return dict(hits=result["hits"], raw=result["raw"], scores=scores, diagnosis=diagnosis,
                ms=elapsed, retrieval_ms=result["retrieval_ms"], model_id=result["model_id"],
                input_tokens=result["usage"].get("input_tokens"),
                output_tokens=result["usage"].get("output_tokens"))


def summarize(rows):
    metrics = {"attempted": len(rows), "graph_completed": sum(r["execution"] == "OK" for r in rows)}
    for context in dict.fromkeys(r["context"] for r in rows):
        batch = [r for r in rows if r["context"] == context and r["execution"] == "OK"]
        if not batch:
            continue
        metrics[f"{context}_n"] = len(batch)
        for name in RUBRIC:
            values = [r[name] for r in batch if r[name] is not None]
            if values:
                metrics[f"{context}_{name}"] = mean(values)
        recall = metrics.get(f"{context}_recall")
        precision = metrics.get(f"{context}_precision")
        if recall is not None:
            metrics[f"{context}_retrieval_n"] = sum(r["recall"] is not None for r in batch)
            retrieval = f"recall {recall:.1%} | precision {precision:.1%}"
        else:
            retrieval = "recall - | precision -"
        print(f"{context:<7} {retrieval} | context {sum(r['context_pass'] for r in batch)}"
              f"/{len(batch)} | task {sum(r['task_pass'] for r in batch)}/{len(batch)}")
    return metrics


def run_batch(model, suite, cutoffs, mode):
    cases = ["single", "two_sources"] if suite == "smoke" else list(CASES)
    planned = len(cases) * len(cutoffs)
    print(f"E2 {mode} | {planned} trials | one model request per trial")
    configure_tracking(f"E2 - Filing retrieval ({mode})")
    rows = []
    columns = ["case", "context", "execution", "diagnosis", "ranked_ids", "required_ids",
               *RUBRIC, "ms", "retrieval_ms", "model_id", "input_tokens", "output_tokens",
               "error", "trace_id"]

    with closing(Index()) as index, mlflow.start_run(run_name=f"{mode}-{suite}") as run:
        graph = build_graph(index, model)

        @mlflow.trace(name="filing_task_e2")
        def trial(case, k):
            return run_trial(graph, case, k)

        mlflow.log_params(dict(mode=mode, suite=suite, cutoffs=str(cutoffs), planned=planned,
                               model=MODEL if mode == "live" else "mock", temperature=0,
                               max_tokens=MAX_TOKENS, sqlite=sqlite3.sqlite_version,
                               corpus_sha256=sha256(CORPUS.read_bytes()).hexdigest(), commit=revision()))
        path = Path("results") / f"e2-{mode}-{run.info.run_id}.csv"
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for case, k in product(cases, cutoffs):
                context = f"k{k}" if k else "oracle"
                row = dict(case=case, context=context, required_ids=" ".join(GOLD[case].ids))
                try:
                    result = trial(case, k)
                except httpx.HTTPError as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", "")
                    row.update(execution="API_ERROR", error=f"{type(exc).__name__} {status}")
                else:
                    row.update(execution="OK", ranked_ids=" ".join(d["id"] for d in result["hits"]),
                               **result["scores"])
                    row["model_id"] = result["model_id"] if mode == "live" else "mock"
                    for key in ("diagnosis", "ms", "retrieval_ms", "input_tokens", "output_tokens"):
                        row[key] = result[key]
                row["trace_id"] = mlflow.get_last_active_trace_id()
                for name, reason in RUBRIC.items():
                    if row.get(name) is not None:
                        mlflow.log_feedback(trace_id=row["trace_id"], name=name,
                                            value=row[name], rationale=reason)
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(f"{case:<13} {context:<7} {row.get('ranked_ids') or '-':<20} "
                      f"{row.get('diagnosis') or row.get('error')}", flush=True)
                if row["execution"] == "API_ERROR":
                    break
        mlflow.log_metrics(summarize(rows))
        mlflow.log_artifact(str(path))
        print(path)
        if rows[-1]["execution"] == "API_ERROR":
            raise SystemExit("Stopped on provider error. Partial CSV saved. Check the HTTP status.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send synthetic prompts to Mistral. May incur charges.")
    parser.add_argument("--suite", choices=["smoke", "dev"], default="smoke")
    parser.add_argument("--k", nargs="+", type=int, choices=range(1, 6), default=[1, 3],
                        help="One or more retrieval depths. Default: 1 3.")
    parser.add_argument("--oracle", action="store_true", help="Add a labelled evidence control for each case.")
    args = parser.parse_args()
    if len(set(args.k)) != len(args.k):
        parser.error("Choose distinct k values.")
    cutoffs = args.k + ([None] if args.oracle else [])
    key = credentials() if args.live else None
    model = make_model(key, responder=offline_completion)
    run_batch(model, args.suite, cutoffs, "live" if args.live else "offline")


if __name__ == "__main__":
    main()
