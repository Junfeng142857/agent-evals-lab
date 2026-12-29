"""Compare E1 smoke trials. Reuse an existing A run for zero-call D replay."""
import argparse
import csv
from pathlib import Path
import re

from run_e1 import credentials, run_batch
import mlflow
from e1_agent import E1_RUBRIC, GOLD, MAX_TOKENS, MAX_TURNS, MODEL, parse_answer
from e1_model import fenced_completion, make_model
from graders import answer_scores, passed
from tracking import configure_tracking

QUARTER = "2025-Q2"
FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)


def inspect_reply(raw, audit):
    """Recognize just a single outer JSON fence. Never extract JSON from prose."""
    match = FENCE.fullmatch(raw.strip())
    answer, valid = parse_answer(match[1] if match else raw)
    if not valid:
        return False, {"grounded": None, "numeric": None}
    return bool(match), answer_scores(answer, audit, GOLD[QUARTER])


def compare_row(variant, case, trace_id, result):
    """Preserve raw scores. Only D can change the text the application consumes."""
    scores = result["scores"]
    fenced, content = inspect_reply(result["raw"], result["audit"])
    unwrapped = variant == "D" and fenced
    app_scores = dict(scores)
    if unwrapped:
        app_scores.update(content, format_ok=True)
    return dict(
        variant=variant, case=case, saved=scores["completion"], recovery=scores["recovery"],
        raw_format=scores["format_ok"], strict_pass=result["overall"],
        content_numeric=content["numeric"], content_grounded=content["grounded"],
        unwrapped=unwrapped, app_pass=passed(app_scores),
        schema_requested=result.get("schema_requested", False),
        model_calls=0 if variant == "D" else result["model_calls"], trace_id=trace_id,
    )


def load_pair(run_id, variant, mode):
    """Match by task inputs, since MLflow may return traces in either order."""
    run = mlflow.get_run(run_id)
    params = run.data.params
    expected = dict(mode=mode, suite="smoke", repeats="1", temperature="0",
                    max_tokens=str(MAX_TOKENS), max_turns=str(MAX_TURNS),
                    model=MODEL if mode == "live" else "mock")
    # Original E1 smoke runs predate the variant parameter.
    if (run.info.status != "FINISHED" or params.get("variant", "A") != variant
            or any(params.get(k) != v for k, v in expected.items())):
        raise SystemExit(f"Expected a finished {mode} E1-{variant} smoke run with one repeat.")
    traces = mlflow.search_traces(locations=[run.info.experiment_id], run_id=run_id,
                                  return_type="list", max_results=3)
    pair = {}
    for trace in traces:
        roots = [s for s in trace.search_spans(name="filing_task_e1") if not s.parent_id]
        if len(roots) != 1:
            raise SystemExit(f"Missing or ambiguous E1 root in {trace.info.trace_id}.")
        inputs, result = roots[0].inputs, roots[0].outputs
        timeout = inputs.get("timeout_once")
        if (inputs.get("quarter") != QUARTER or inputs.get("repeat") != 1
                or not isinstance(timeout, bool) or timeout in pair
                or not isinstance(result, dict) or not isinstance(result.get("raw"), str)
                or set(result.get("scores", {})) != set(E1_RUBRIC)):
            raise SystemExit(f"Unmatched, incomplete or duplicate trial in {run_id}. Check Traces.")
        pair[timeout] = (trace.info.trace_id, result)
    if set(pair) != {False, True}:
        raise SystemExit(f"Expected one clean and one timeout trace in {run_id}.")
    return pair


def report(pairs, run_ids, mode):
    rows = []
    for variant, pair in pairs.items():
        for timeout, case in [(False, "clean"), (True, "timeout")]:
            rows.append(compare_row(variant, case, *pair[timeout]))

    flags = {True: "yes", False: "no", None: "-"}
    print("\nVariant  Case      Saved  Retry  Raw JSON  Number  Grounded  Strict  App  Calls")
    for row in rows:
        print(f"{row['variant']:<9}{row['case']:<10}{flags[row['saved']]:<7}"
              f"{flags[row['recovery']]:<7}{flags[row['raw_format']]:<10}"
              f"{flags[row['content_numeric']]:<8}{flags[row['content_grounded']]:<10}"
              f"{flags[row['strict_pass']]:<8}{flags[row['app_pass']]:<5}{row['model_calls']}")
    print("D replays A. Strict grades the original reply. App allows one valid fence in D.")
    with mlflow.start_run(run_name=f"compare-{mode}-{''.join(pairs)}") as run:
        mlflow.log_params({"mode": mode, "suite": "smoke", "D_replays": "A",
                           **{f"{v}_run": rid for v, rid in run_ids.items()}})
        mlflow.log_metrics({
            f"{v}_{field}": sum(row[field] for row in rows if row["variant"] == v)
            for v in pairs for field in ("saved", "raw_format", "strict_pass", "app_pass", "model_calls")
        })
        output = Path("results") / f"e1-compare-{mode}-{run.info.run_id}.csv"
        output.parent.mkdir(exist_ok=True)
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        mlflow.log_artifact(str(output))
        print(output)
    return rows


def compare(baseline_run=None, live=False):
    if live and not baseline_run:
        raise SystemExit("--live requires --baseline-run with the existing live E1-A run ID.")
    if baseline_run:
        configure_tracking("E1 - Filing research (live)")
        mode = "live"
    else:
        mode = "offline"
        print("Offline fixtures use fenced A and plain B/C. They test wiring only.")
        baseline_run = run_batch(make_model(responder=fenced_completion), "smoke", 1, mode,
                                 fixture="fenced")
    run_ids = {"A": baseline_run}
    pairs = {"A": load_pair(baseline_run, "A", mode)}
    if live or mode == "offline":
        if live:
            print(f"Only B and C call Mistral now (4 trials, at most {4 * MAX_TURNS} calls).")
        model = make_model(credentials() if live else None)
        for variant in ("B", "C"):
            run_ids[variant] = run_batch(model, "smoke", 1, mode, variant)
            pairs[variant] = load_pair(run_ids[variant], variant, mode)
    pairs["D"] = pairs["A"]
    return report(pairs, run_ids, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", help="Existing live E1-A smoke run ID. Alone, replay A/D.")
    parser.add_argument("--live", action="store_true", help="Also run B and C on the paid API.")
    args = parser.parse_args()
    compare(args.baseline_run, args.live)
