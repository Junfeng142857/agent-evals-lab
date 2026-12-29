"""E1. Model-directed tool use, with a fresh synthetic environment per trial."""
import json
import re
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent import TASK, make_tools
from graders import RUBRIC, grade, passed

MODEL = "mistral-small-2603"
MAX_TURNS = 6
MAX_TOKENS = 512
FILINGS = {
    "2025-Q1": {"id": "ACME-Q1", "income": 12, "revenue": 60},
    "2025-Q2": {"id": "ACME-Q2", "income": 30, "revenue": 150},
    "2025-Q3": {"id": "ACME-Q3", "income": 17, "revenue": 100},
    "2025-Q4": {"id": "ACME-Q4", "income": -6, "revenue": 120},
    "2026-Q1": {"id": "ACME-26-Q1", "income": 0, "revenue": 130},
    "2026-Q2": {"id": "ACME-26-Q2", "income": 29, "revenue": 120},
}
# Hand-labelled expectations are passed to the grader only.
GOLD = {
    "2025-Q2": {"margin": "20%", "source": "ACME-Q2"},
    "2025-Q3": {"margin": "17%", "source": "ACME-Q3"},
    "2025-Q4": {"margin": "-5%", "source": "ACME-Q4"},
    "2026-Q1": {"margin": "0%", "source": "ACME-26-Q1"},
    "2026-Q2": {"margin": "24%", "source": "ACME-26-Q2"},
}
INSTRUCTIONS = (
    " Use one tool call at a time. Use income divided by revenue. Round to the "
    "nearest whole percent. Use a signed percentage string for negative values. "
    "Return only a JSON object with exactly two string fields, margin (including "
    "the % sign) and source (the filing ID). Use those same fields in save_report."
)
NO_MARKDOWN = (
    " In your final reply, start with { and end with }. Do not use Markdown, "
    "code fences, backticks or explanatory text."
)
# Ask the provider to constrain the reply. Keep the raw text for the same
# independent parser and rubric used in A, even if the provider ignores this.
REPORT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "filing_report",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "margin": {"type": "string", "description": "Whole percent ending in %, minus for losses"},
                "source": {"type": "string", "description": "Filing ID"},
            },
            "required": ["margin", "source"],
            "additionalProperties": False,
        },
    },
}
E1_RUBRIC = {
    **RUBRIC,
    "format_ok": "Final reply is a JSON object with exactly margin and source strings.",
    "evidence_first": "Read the requested filing successfully before saving the report.",
}


class AgentLimit(Exception):
    """The model did not finish within the allowed serial tool loop."""


def parse_answer(text):
    # Keep malformed output visible to the grader instead of crashing the batch.
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        obj = None
    valid = (isinstance(obj, dict) and set(obj) == {"margin", "source"}
             and all(isinstance(v, str) for v in obj.values())
             and bool(re.fullmatch(r"-?[0-9]+%", obj["margin"]))
             and bool(obj["source"].strip()))
    return (obj if valid else {"margin": None, "source": None}), valid


def run_trial(model, quarter, timeout_once, variant="A"):
    if variant not in ("A", "B", "C"):
        raise ValueError("Choose A, B or C. D replays A without invoking the agent.")
    tools, audit, files = make_tools(FILINGS, timeout_once=timeout_once)
    bound = model.bind_tools(tools, tool_choice="auto", parallel_tool_calls=False)
    question = TASK.replace("2025-Q2", quarter) + INSTRUCTIONS
    if variant == "B":
        question += NO_MARKDOWN
    schema_requested = False

    def decide(state: MessagesState):
        nonlocal schema_requested
        # Only a successful save populates files. C replaces the next normal
        # model turn with a tool-free final turn, without adding another call.
        if variant == "C" and files:
            schema_requested = True
            reply = model.invoke(state["messages"], response_format=REPORT_FORMAT)
            if reply.tool_calls:
                raise AgentLimit("Unexpected tool request during finalization")
        else:
            reply = bound.invoke(state["messages"])
        if reply.invalid_tool_calls or len(reply.tool_calls) > 1:
            raise AgentLimit("Invalid or parallel tool request")
        turns = 1 + sum(isinstance(m, AIMessage) for m in state["messages"])
        if turns >= MAX_TURNS and reply.tool_calls:
            raise AgentLimit("Model turn limit reached")
        return {"messages": [reply]}

    def route(state: MessagesState):
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("decide", decide)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "decide")
    graph.add_conditional_edges("decide", route)
    graph.add_edge("tools", "decide")
    app = graph.compile()

    start = perf_counter()
    result = app.invoke({"messages": [HumanMessage(content=question)]})
    elapsed = round(1000 * (perf_counter() - start), 2)
    messages = result["messages"]
    replies = [m for m in messages if isinstance(m, AIMessage)]
    raw = replies[-1].text
    answer, valid = parse_answer(raw)
    seen = dict(messages=messages, files=files, audit=audit, answer=answer)
    reference = GOLD[quarter]
    scores = grade(seen, quarter=quarter, reference=reference)
    scores["format_ok"] = valid
    # E0 checked only whether *any* read preceded the write. Check the right ID too.
    events = [event["event"] for event in audit]
    before = audit[:events.index("write")] if "write" in events else []
    scores["evidence_first"] = any(
        event.get("doc", {}).get("id") == reference["source"] for event in before
    ) if "write" in events else None

    def tokens(key):
        return (sum(m.usage_metadata[key] for m in replies)
                if all(m.usage_metadata for m in replies) else None)

    return {
        "variant": variant, "schema_requested": schema_requested,
        "answer": answer, "raw": raw, "audit": audit, "files": files,
        "scores": scores, "overall": passed(scores), "ms": elapsed,
        "model_calls": len(replies), "tool_calls": sum(len(m.tool_calls) for m in replies),
        "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens"),
    }
