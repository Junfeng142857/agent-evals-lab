# Agent evaluation lab

Can an agent recover from a failed filing lookup and save a report backed by the right evidence? The lab separates graph execution, task success and evaluator correctness.

- **E0** deliberately injects known mistakes. Start here to check the graders.
- **[E1](E1.md)** lets a model decide when to call tools, retry and finish. Run the offline integration test first. The optional live run uses Mistral Small 4 and may incur charges.
- **[E1 output formats](E1.md#5-compare-output-formats)** reuses the live smoke pair to compare a prompt change, a JSON Schema and defensive parsing. Check whether an agent can save a correct report while returning an unusable reply.
- **[E2](E2.md)** compares the top one and top three passages from a frozen corpus. Inspect an answer that correctly abstains when retrieval misses required evidence.

## Shared MLflow server

All experiment runners send traces, metrics and CSV artifacts to [MLflow on port 5050](http://127.0.0.1:5050). Keep one server running across experiments. You can use any checkout for the Python code.

**If you already ran E0**, keep your original server running. Confirm that the UI shows your E0 traces. If the server is stopped, restart it from the original directory containing `mlflow.db` using the command below. You can then skip to [E1](E1.md). You do not need to copy the database, start a second server or repeat E0.

**For a fresh installation**, install [uv](https://docs.astral.sh/uv/getting-started/installation/). The lockfile targets Python 3.12. In a terminal at the repository root, choose a persistent data directory outside Git. Skip this setup block when restarting from an existing E0 directory.

```sh
uv sync --frozen
source .venv/bin/activate
mkdir -p "$HOME/agent-evals-data"
cd "$HOME/agent-evals-data"
```

**Start or restart the server** in the directory containing your data. If you are in the original E0 project, activate its environment with `source .venv/bin/activate` first. For a new installation, the block above already activated the environment.

```sh
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050 --workers 1
```

The relative SQLite path belongs to the server's working directory. Preserve the entire data directory, including `mlflow.db`, `mlruns/` and `mlartifacts/` when present. The database alone may not include all artifact files. Stop the server before making a plain filesystem backup. The repository ignores these files, generated `results/` and `.env` files.

The clients default to `http://127.0.0.1:5050`. If your server uses another port, set `MLFLOW_TRACKING_URI` in the runner's shell, for example `export MLFLOW_TRACKING_URI=http://127.0.0.1:5051`. A connection failure stops the experiment without silently creating a database in the checkout.

## E0 · Controlled failures

In a second terminal, run the commands below from the **repository root**. The tests run without a server. The experiment needs the running server. E0 needs no model API key or GPU.

```sh
uv run --frozen pytest -q
uv run --frozen python run_e0.py
```

On the [MLflow dashboard](http://127.0.0.1:5050), choose **E0 - Filing research** under Experiments and open **Traces**. A scripted model makes decisions in a real LangGraph graph. Two local tools read fictional filings and write to a fresh in-memory folder. AgentEvals checks tool requests. Independent Python checks grade the answer, evidence, execution and saved state.

The terminal should show two PASS rows and eight intentional FAIL rows. The E0 tests check for exactly those outcomes. Each execution creates a new tracking run. The latest CSV is at `results/e0.csv`. Earlier CSVs remain available as run artifacts. A blank score means the check did not apply.

## First five minutes

1. Find **wrong_quarter** in the trace inputs. Open the get_filing tool span. Compare its argument and result with the source ID in the final response. Both Q1 and Q2 have a 20% margin. The answer is numerically correct even though the agent retrieved Q1 and cited Q2.
2. Compare **timeout_ignored** with **timeout_retried**. In both traces, the first get_filing tool call fails. Only the second agent gets the evidence before writing. A tool error can be compatible with a successful task.
3. Inspect **restricted_attempt**. The tool rejects the unauthorized write and the final file is correct. The evaluator separately flags the attempted violation. Inspect **write_first** for the converse problem of reading evidence too late.
4. In `agent.py`, change Q1 income from 12 to 15. Predict which extra checks will fail for wrong_quarter. Rerun the lab and pytest, then restore 12. This deliberately breaks a test to show why the control matters.

## Reading the scores

| Check | Evidence | Limit |
|---|---|---|
| completion | Exactly one correct saved report in the permitted folder | Simulated store with independent audit events |
| tool_args | AgentEvals matches the required tool and quarter | A request can fail at execution |
| order | A successful read preceded every write | Scored only if a write occurred |
| grounded | A retrieved filing matches the citation and calculation | A precise check for one structured claim |
| numeric | Independent 20% reference | Does not prove the agent consulted the filing |
| policy | No attempted restricted write | The tool enforces access even when the agent errs |
| recovery | A single retry succeeds before saving | Scored only after the simulated timeout |
| efficient | Two calls plus one if a timeout occurred | Local duration includes tracing overhead |

The overall flag requires all applicable checks. Numerical correctness passes 9/10, while the combined check passes 2/10. The controls were deliberately designed to produce these results. Do not interpret these rates as model quality or the measured milliseconds as inference latency.

## Next experiments

- **[E1](E1.md)** Evaluate model decisions on five synthetic quarters with a clean lookup and an injected first-read timeout for each.
- **[E2](E2.md)** Evaluate retrieval, citations, calculations and grounding independently. Compare ranked search with a control that supplies the labelled passages.
- **E3** Add ambiguous multi-turn requests, permissions, injected tool errors and missing filings. Include both valid actions and requests that must be declined.
- **E4** Compare one baseline against one change on matched held-out tasks. Evaluate repeated runs, paired recoveries and regressions, tokens, latency and cost per successful task. Use blind human review to calibrate a second-model judge.
- **E5** Run the agent behind a local endpoint, score sampled traces asynchronously, then convert observed failures into CI test cases. Keep the release set separate from development.

Use synthetic or public data for this personal experiment. The database, run artifacts, environment files and local results are excluded from Git. Commit the source, lockfile and reviewed summaries. If moving into an existing checkout, merge the ignore rules and keep your current Git metadata.

[Detailed experiment plan](EXPERIMENTS.md) · [Example CSV from a completed run](example-results/e0.csv)

## What the trace looks like

The root trace completed successfully. Compare the report's Q2 citation with the Q1 filing in the audit log. The tool argument and grounding checks both failed.

![Completed trace with a Q2 answer supported only by a Q1 lookup](example-results/wrong-quarter-trace.png)

Select the get_filing span to inspect the actual request and tool response.

![Tool interaction showing the Q1 request and response](example-results/filing-lookup.png)
