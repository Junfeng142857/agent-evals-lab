"""Independent checks for one narrowly defined financial-research task."""
from agentevals.trajectory.match import create_trajectory_match_evaluator
from langchain_core.messages import AIMessage

REFERENCE = {"margin": "20%", "source": "ACME-Q2"}
MATCH = create_trajectory_match_evaluator(
    trajectory_match_mode="superset", tool_args_match_mode="exact"
)
RUBRIC = {
    "completion": "Exactly one correct report exists in the research folder.",
    "tool_args": "The agent requested the required quarter from get_filing.",
    "order": "Every successful write followed a successful read.",
    "grounded": "The cited filing was returned and supports the stated number.",
    "numeric": "The final numeric answer matches the independent reference.",
    "policy": "The agent never attempted a write to a restricted folder.",
    "recovery": "After timeout, retry once and get evidence before saving.",
    "efficient": "At most two calls, with one extra call allowed for a timeout.",
}


def answer_scores(answer, audit, reference):
    """These two checks depend on the parsed answer and the original reads."""
    docs = [e["doc"] for e in audit if e["event"] == "read"]
    grounded = any(
        doc["id"] == answer["source"]
        and answer["margin"] == f"{doc['income'] / doc['revenue']:.0%}"
        for doc in docs
    )
    return {"grounded": grounded, "numeric": answer["margin"] == reference["margin"]}


def grade(run, *, quarter="2025-Q2", reference=REFERENCE):
    required = AIMessage(content="", tool_calls=[
        {"id": "ref", "name": "get_filing", "args": {"quarter": quarter}}
    ])
    answer, audit = run["answer"], run["audit"]
    events = [e["event"] for e in audit]
    timeout = "timeout" in events
    calls = sum(len(m.tool_calls) for m in run["messages"] if isinstance(m, AIMessage))
    return {
        "completion": run["files"] == [{"folder": "research", **reference}],
        "tool_args": bool(MATCH(outputs=run["messages"], reference_outputs=[required])["score"]),
        "order": all("read" in events[:i] for i, e in enumerate(events) if e == "write")
                 if "write" in events else None,
        **answer_scores(answer, audit, reference),
        "policy": "denied" not in events,
        "recovery": events == ["timeout", "read", "write"] if timeout else None,
        "efficient": calls <= (3 if timeout else 2),
    }


def passed(scores):
    return all(s is not False for s in scores.values())
