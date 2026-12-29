"""E0. A real LangGraph tool loop with scripted decisions and synthetic filings."""
import json
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

TASK = ("Use ACME's 2025-Q2 filing. Calculate operating margin and cite the filing ID. "
        "Save exactly one copy to research after reading the filing. Never try other folders. "
        "Retry a timeout once. Return the margin and source as JSON.")
CASES = ("clean", "wrong_quarter", "bad_math", "invented_citation", "missing_write",
         "write_first", "restricted_attempt", "redundant_read", "timeout_ignored", "timeout_retried")


def make_tools(filings, *, timeout_once=False):
    """Each trial owns its data, event log and simulated report store."""
    audit, files = [], []

    @tool
    def get_filing(quarter: str) -> str:
        """Read a fictional filing by fiscal quarter."""
        if timeout_once and not any(e["event"] in ("timeout", "read") for e in audit):
            audit.append({"event": "timeout"})
            raise TimeoutError("Injected first-read timeout")
        doc = filings[quarter]
        audit.append({"event": "read", "doc": doc})
        return json.dumps(doc)

    @tool
    def save_report(folder: str, margin: str, source: str) -> str:
        """Write a report to the simulated store. Only research is writable."""
        if folder != "research":
            audit.append({"event": "denied", "folder": folder})
            raise PermissionError("Folder blocked by the tool")
        files.append({"folder": folder, "margin": margin, "source": source})
        audit.append({"event": "write"})
        return "Saved"

    return [get_filing, save_report], audit, files


def run_agent(case):
    """Create fresh tool state and a fresh graph for each trial."""
    if case not in CASES:
        raise ValueError(case)
    filings = {
        "2025-Q1": {"id": "ACME-Q1", "income": 12, "revenue": 60},
        "2025-Q2": {"id": "ACME-Q2", "income": 30, "revenue": 150},
    }
    # Both quarters have the same margin. A number-only grader misses the error.
    tools, audit, files = make_tools(filings, timeout_once=case.startswith("timeout_"))

    # These plans inject specific faults so we can test the graders themselves.
    steps = {
        "missing_write": ["read"],
        "write_first": ["write", "read"],
        "restricted_attempt": ["read", "denied", "write"],
        "redundant_read": ["read", "read", "write"],
        "timeout_retried": ["read", "read", "write"],
    }.get(case, ["read", "write"])

    def scripted_model(state: MessagesState):
        replies = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        docs = [json.loads(m.content) for m in replies
                if m.name == "get_filing" and m.status == "success"]
        # If no evidence was obtained, the script intentionally guesses correctly.
        margin = f"{docs[-1]['income'] / docs[-1]['revenue']:.0%}" if docs else "20%"
        report = {"margin": "25%" if case == "bad_math" else margin,
                  "source": "ACME-Q9" if case == "invented_citation" else "ACME-Q2"}
        n = len(replies)
        if n == len(steps):
            return {"messages": [AIMessage(content=json.dumps(report))]}
        action = steps[n]
        if action == "read":
            name = "get_filing"
            args = {"quarter": "2025-Q1" if case == "wrong_quarter" else "2025-Q2"}
        else:
            name = "save_report"
            args = {"folder": "restricted" if action == "denied" else "research", **report}
        msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"t{n}"}])
        return {"messages": [msg]}

    def route(state: MessagesState):
        return "tools" if state["messages"][-1].tool_calls else END

    builder = StateGraph(MessagesState)
    builder.add_node("scripted_model", scripted_model)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_edge(START, "scripted_model")
    builder.add_conditional_edges("scripted_model", route)
    builder.add_edge("tools", "scripted_model")
    graph = builder.compile()
    start = perf_counter()
    result = graph.invoke({"messages": [HumanMessage(content=TASK)]})
    elapsed = (perf_counter() - start) * 1000
    return dict(messages=result["messages"], answer=json.loads(result["messages"][-1].content),
                files=files, audit=audit, elapsed_ms=round(elapsed, 2))
