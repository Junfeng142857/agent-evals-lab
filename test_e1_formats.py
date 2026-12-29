"""Test actual HTTP request bodies and replay behavior without using an API key."""
from copy import deepcopy
import json
from types import SimpleNamespace

import httpx
import pytest

import compare_e1 as comparison
from e1_agent import GOLD, NO_MARKDOWN, run_trial
from e1_model import fenced_completion, make_model, mock_completion


def capture_run(variant, timeout, responder=mock_completion):
    requests = []

    def capture(request):
        assert request.url.host == "offline.invalid"
        requests.append(json.loads(request.content))
        return responder(request)

    return run_trial(make_model(responder=capture), "2025-Q2", timeout, variant), requests


@pytest.mark.parametrize("timeout", [False, True])
def test_only_prompt_or_final_request_changes(timeout):
    a, baseline = capture_run("A", timeout)
    b, prompt = capture_run("B", timeout)
    c, schema = capture_run("C", timeout)
    assert a["overall"] and b["overall"] and c["overall"]
    assert a["audit"] == b["audit"] == c["audit"]
    assert len(baseline) == len(prompt) == len(schema) == (4 if timeout else 3)
    for request in prompt:
        user = request["messages"][0]
        assert user["content"].endswith(NO_MARKDOWN)
        user["content"] = user["content"].removesuffix(NO_MARKDOWN)
    assert prompt == baseline
    assert not a["schema_requested"] and not b["schema_requested"] and c["schema_requested"]
    assert schema[:-1] == baseline[:-1]
    final = schema[-1]
    assert final["messages"] == baseline[-1]["messages"]
    assert final["messages"][-1]["content"] == "Saved"
    assert not {"tools", "tool_choice", "parallel_tool_calls"}.intersection(final)
    assert final["response_format"]["type"] == "json_schema"
    contract = final["response_format"]["json_schema"]
    assert contract["strict"] is True
    assert set(contract["schema"]["required"]) == {"margin", "source"}
    assert contract["schema"]["additionalProperties"] is False
    assert "ACME-Q2" not in json.dumps(contract) and "20%" not in json.dumps(contract)


def test_c_does_not_hide_early_exits_or_provider_violations():
    def early_exit(request):
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
            "message": {"role": "assistant", "content": "No report"}}]})

    out, requests = capture_run("C", False, early_exit)
    assert not out["schema_requested"] and "response_format" not in requests[0]
    assert not out["overall"]
    out, _ = capture_run("C", True, fenced_completion)
    assert out["schema_requested"] and not out["scores"]["format_ok"] and not out["overall"]


@pytest.mark.parametrize("timeout", [False, True])
def test_d_preserves_original_and_only_changes_application_result(timeout):
    out, _ = capture_run("A", timeout, fenced_completion)
    original = deepcopy(out)
    a = comparison.compare_row("A", "case", "trace", out)
    d = comparison.compare_row("D", "case", "trace", out)
    assert out == original and not a["app_pass"] and d["app_pass"]
    assert d["unwrapped"] and d["model_calls"] == 0
    assert not d["raw_format"] and not d["strict_pass"]
    assert d["content_numeric"] and d["content_grounded"]
    assert d["trace_id"] == a["trace_id"]
    assert d["recovery"] is (True if timeout else None)
    out["scores"]["policy"] = False
    assert not comparison.compare_row("D", "case", "trace", out)["app_pass"]
    with pytest.raises(ValueError, match="replays"):
        run_trial(make_model(), "2025-Q2", timeout, "D")


@pytest.mark.parametrize("raw,numeric,grounded", [
    ('{"margin":"25%","source":"ACME-Q2"}', False, False),
    ('{"margin":"20%","source":"ACME-Q3"}', True, False),
    ('{"margin":"20%","source":"ACME-Q2","extra":true}', None, None),
    ('{"margin":20,"source":"ACME-Q2"}', None, None),
    ('broken', None, None),
])
def test_unwrapping_cannot_fix_the_answer(raw, numeric, grounded):
    out, _ = capture_run("A", False, fenced_completion)
    out["raw"] = "```json\n" + raw + "\n```"
    d = comparison.compare_row("D", "clean", "trace", out)
    assert not d["app_pass"]
    assert d["content_numeric"] is numeric and d["content_grounded"] is grounded


def test_parser_accepts_only_bare_json_or_one_full_fence():
    body = json.dumps(GOLD["2025-Q2"])
    fence = "```JSON\r\n" + body + "\r\n```"
    assert comparison.inspect_reply(body, [])[0] is False
    assert comparison.inspect_reply(fence, [])[0] is True
    for raw in ("Here is JSON\n" + fence, fence + " done", fence + "\n" + fence,
                fence.replace("JSON", "python"), fence[:-1]):
        assert comparison.inspect_reply(raw, []) == (False, {"grounded": None, "numeric": None})


def test_original_live_pair_is_required_before_spending(monkeypatch):
    monkeypatch.setattr(comparison, "credentials", lambda: pytest.fail("unexpected prompt"))
    monkeypatch.setattr(comparison, "configure_tracking", lambda *args: None)
    with pytest.raises(SystemExit, match="--baseline-run"):
        comparison.compare(live=True)
    wrong = SimpleNamespace(info=SimpleNamespace(status="FINISHED"), data=SimpleNamespace(
        params={"mode": "offline"}))
    monkeypatch.setattr(comparison.mlflow, "get_run", lambda _: wrong)
    with pytest.raises(SystemExit, match="live E1-A"):
        comparison.compare("invalid-baseline", live=True)


def test_replay_never_creates_a_model(monkeypatch):
    pair = {k: (str(k), capture_run("A", k, fenced_completion)[0]) for k in [False, True]}
    monkeypatch.setattr(comparison, "credentials", lambda: pytest.fail("unexpected key"))
    monkeypatch.setattr(comparison, "make_model", lambda *args: pytest.fail("unexpected model"))
    monkeypatch.setattr(comparison, "configure_tracking", lambda *args: None)
    monkeypatch.setattr(comparison, "load_pair", lambda *args: pair)
    monkeypatch.setattr(comparison, "report", lambda pairs, ids, mode: pairs)
    assert comparison.compare("original") == {"A": pair, "D": pair}


def test_load_pre_variant_run_checks_both_trial_identities(monkeypatch):
    params = dict(mode="live", model=comparison.MODEL, suite="smoke", repeats="1",
                  temperature="0", max_tokens="512", max_turns="6")
    run = SimpleNamespace(info=SimpleNamespace(status="FINISHED", experiment_id="3"),
                          data=SimpleNamespace(params=params))
    monkeypatch.setattr(comparison.mlflow, "get_run", lambda _: run)

    def trace(timeout):
        root = SimpleNamespace(parent_id=None,
                               inputs=dict(quarter="2025-Q2", repeat=1, timeout_once=timeout),
                               outputs=capture_run("A", timeout, fenced_completion)[0])
        return SimpleNamespace(info=SimpleNamespace(trace_id=str(timeout)),
                               search_spans=lambda name: [root])

    traces = [trace(True), trace(False)]
    monkeypatch.setattr(comparison.mlflow, "search_traces", lambda **kwargs: traces)
    pair = comparison.load_pair("original", "A", "live")
    assert pair[False][0] == "False" and pair[True][0] == "True"
    traces.pop()
    with pytest.raises(SystemExit, match="one clean"):
        comparison.load_pair("original", "A", "live")
    traces.append(traces[0])
    with pytest.raises(SystemExit, match="duplicate"):
        comparison.load_pair("original", "A", "live")
