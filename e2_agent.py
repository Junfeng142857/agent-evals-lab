"""A read-only LangGraph. The answer node sees only the question and retrieved passages."""
import json
from time import perf_counter
from typing import TypedDict

import httpx
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from e1_agent import MODEL

INSTRUCTIONS = (
    "Use only the provided passages for the requested issuer and period. For a reported "
    "margin use a filing, never a forecast. Divide operating income by revenue and round "
    "to the nearest whole percent, with a % suffix and a minus sign only for a loss. "
    "When need_driver is true, copy the matching note's entire text verbatim into driver. "
    "Otherwise use an empty driver string. Return status answered and cite exactly the "
    "ID of the filing and, if requested, the ID of the note in citations. If any required "
    "evidence is missing, return status insufficient_evidence, empty strings for margin "
    "and driver and an empty citations array."
)
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "filing_research",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
                "margin": {"type": "string"},
                "driver": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "margin", "driver", "citations"],
            "additionalProperties": False,
        },
    },
}


class State(TypedDict, total=False):
    request: dict
    k: int | None
    oracle_ids: tuple[str, ...]
    hits: list[dict]
    raw: str
    usage: dict
    model_id: str
    retrieval_ms: float


def build_graph(index, model):
    def retrieve(state):
        start = perf_counter()
        if state["k"] is None:
            hits = [index.docs[i] for i in state["oracle_ids"]]
        else:
            hits = index.search(state["request"]["question"], state["k"])
        return {"hits": hits, "retrieval_ms": round((perf_counter() - start) * 1000, 3)}

    def answer(state):
        prompt = json.dumps({"instructions": INSTRUCTIONS, "request": state["request"],
                             "passages": state["hits"]})
        reply = model.invoke([HumanMessage(content=prompt)], response_format=RESPONSE_FORMAT)
        return {"raw": reply.text, "usage": reply.usage_metadata or {},
                "model_id": reply.response_metadata.get("model_name", "")}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def offline_completion(request):
    """Test double for the frozen document grammar. No answer labels, case IDs or network."""
    payload = json.loads(request.content)
    prompt = json.loads(payload["messages"][0]["content"])
    task = prompt["request"]
    matches = {d["kind"]: d for d in prompt["passages"]
               if d["issuer"] == task["issuer"] and d["period"] == task["period"]}
    filing = matches.get("filing")
    note = matches.get("note") if task["need_driver"] else None
    result = dict(status="insufficient_evidence", margin="", driver="", citations=[])
    if filing and (note or not task["need_driver"]):
        text = filing["text"]
        revenue = int(text.split("Revenue ")[1].split(".")[0])
        income = int(text.split("Operating income ")[1].split(".")[0])
        result = dict(status="answered", margin=f"{income / revenue:.0%}",
                      driver=note["text"] if note else "",
                      citations=[filing["id"]] + ([note["id"]] if note else []))
    return httpx.Response(200, json={
        "model": MODEL, "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": json.dumps(result)}}]
    })
