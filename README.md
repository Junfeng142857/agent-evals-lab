# Agent evaluation lab

Can an agent recover from a failed filing lookup and save a report backed by the right evidence? The lab separates graph execution, task success and evaluator correctness.

- **E0** deliberately injects known mistakes. Start here to check the graders.
- **[E1](E1.md)** lets a model decide when to call tools, retry and finish. Run the offline integration test first. The optional live run uses Mistral Small 4 and may incur charges.

## E0 · Controlled failures

E0 is a repeatable check of the evaluation system. A scripted model makes decisions in a real LangGraph graph. Two local tools read fictional filings and write to a fresh, in-memory folder. AgentEvals checks tool requests. Independent Python checks grade the final answer, evidence, execution and saved state. MLflow records the traces and scores in a local SQLite database.

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in this folder. The lockfile targets Python 3.12. The first run downloads the Python packages. No GPU, API key, Docker or hosted tracking account is required.

```sh
uv run --frozen python run_e0.py
uv run --frozen pytest -q
uv run --frozen mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050 --workers 1
```

Open [MLflow](http://127.0.0.1:5050), choose **E0 - Filing research** under Experiments and open **Traces**. Keep the server running while you explore. Use Ctrl+C to stop it. If the port is in use, change the port in the command and URL. Always launch both commands from the same working directory.

The terminal should show two PASS rows and eight intentional FAIL rows. All ten pytest tests should pass because the test suite checks for exactly those outcomes. Each execution creates a new tracking run. The latest CSV is at `results/e0.csv`. Earlier CSVs remain available as run artifacts. A blank score means the check did not apply.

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
- **E2** Add retrieval over a frozen corpus and evaluate evidence recall, grounded claims, citations and calculations independently.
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
