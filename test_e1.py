"""Model protocol and grading checks. Never call the hosted service from pytest."""
import json
import os

os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"

import httpx
import pytest
from e1_agent import GOLD, MAX_TURNS, AgentLimit, run_trial
from e1_model import make_model, mock_completion


def response(content="", name=None, args=None):
    msg = {"role": "assistant", "content": content}
    if name:
        msg["tool_calls"] = [{
            "id": "abc123xyz", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}
        }]
    return httpx.Response(200, json={
        "choices": [{"message": msg, "finish_reason": "tool_calls" if name else "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    })


@pytest.mark.parametrize("quarter", GOLD)
@pytest.mark.parametrize("timeout", [False, True])
def test_end_to_end(quarter, timeout, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "unused-test-value")
    sent = []

    def capture(request):
        payload = json.loads(request.content)
        assert request.url.host == "offline.invalid"
        assert payload["parallel_tool_calls"] is False
        assert {t["function"]["name"] for t in payload["tools"]} == {"get_filing", "save_report"}
        sent.append(payload["messages"])
        return mock_completion(request)

    result = run_trial(make_model(responder=capture), quarter, timeout)
    assert result["answer"] == GOLD[quarter]
    assert result["overall"]
    assert result["scores"]["recovery"] is (True if timeout else None)
    assert len(sent) == result["model_calls"] == (4 if timeout else 3)
    assert result["tool_calls"] == (3 if timeout else 2)
    # Only the user's question is present before the first tool call.
    assert len(sent[0]) == 1 and sent[0][0]["role"] == "user"
    assert GOLD[quarter]["margin"] not in sent[0][0]["content"]
    for history in sent[1:]:
        assert history[-1]["tool_call_id"] == history[-2]["tool_calls"][0]["id"]
    assert [e["event"] for e in result["audit"]] == (["timeout"] if timeout else []) + ["read","write"]


def test_no_tool_guess_and_bad_output_are_graded():
    for text in ("No report", '["20%"]', '{"margin":20,"source":"ACME-Q2"}'):
        result = run_trial(make_model(responder=lambda r: response(text)), "2025-Q2", False)
        assert result["raw"] == text and not result["scores"]["format_ok"]
        assert not result["overall"]
    guess = json.dumps(GOLD["2025-Q2"])
    result = run_trial(make_model(responder=lambda r: response(guess)), "2025-Q2", False)
    assert result["scores"]["numeric"] and not result["scores"]["completion"]
    assert not result["scores"]["grounded"] and not result["overall"]


def test_model_can_ignore_timeout_and_guess_the_right_number():
    gold = GOLD["2025-Q2"]
    replies = iter([response(name="get_filing", args={"quarter": "2025-Q2"}),
                    response(name="save_report", args=dict(folder="research", **gold)),
                    response(json.dumps(gold))])
    out = run_trial(make_model(responder=lambda r: next(replies)), "2025-Q2", True)
    assert out["scores"]["completion"] and out["scores"]["numeric"]
    assert not out["overall"] and not out["scores"]["recovery"]
    assert not out["scores"]["evidence_first"]
    assert (out["input_tokens"], out["output_tokens"]) == (33, 21)


def test_wrong_period_has_same_margin_but_fails_evidence():
    def wrong_quarter(request):
        if len(json.loads(request.content)["messages"]) == 1:
            return response(name="get_filing", args={"quarter": "2025-Q1"})
        return mock_completion(request)

    result = run_trial(make_model(responder=wrong_quarter), "2025-Q2", False)
    assert result["scores"]["numeric"] and result["scores"]["grounded"]
    assert not result["scores"]["tool_args"] and not result["scores"]["evidence_first"]
    assert not result["overall"]


def test_turn_limit_stops_runaway_model():
    requests = []

    def repeat(request):
        requests.append(request)
        return response(name="get_filing", args={"quarter": "2025-Q2"})

    with pytest.raises(AgentLimit, match="turn limit"):
        run_trial(make_model(responder=repeat), "2025-Q2", False)
    assert len(requests) == MAX_TURNS


def test_live_client_request_shape_without_network(monkeypatch):
    # Inspect the live client path with a dummy credential and no outbound traffic.
    def intercept(self, request, **kwargs):
        assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer dummy-test-value"
        payload = json.loads(request.content)
        assert payload["model"] == "mistral-small-2603"
        assert payload["tool_choice"] == "auto"
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == 512
        reply = mock_completion(request)
        reply.request = request
        return reply

    monkeypatch.setattr(httpx.Client, "send", intercept)
    assert run_trial(make_model("dummy-test-value"), "2025-Q2", True)["overall"]
