"""Exercise E2 search, model boundary and counterexamples without an API key."""
from contextlib import closing
import json

import httpx
import pytest

from run_e2 import run_trial, summarize
from e1_model import make_model
from e2_agent import build_graph, offline_completion
from e2_grading import GOLD, grade
from e2_search import CASES, Index, question


@pytest.fixture
def index():
    with closing(Index()) as db:
        yield db


@pytest.mark.parametrize("case,top3", [
    ("single", ["P01", "P07", "P12"]),
    ("two_sources", ["P04", "P09", "P03"]),
    ("same_margin", ["P13", "P02", "P11"]),
    ("loss", ["P06", "P10", "P05"]),
    ("missing", ["P10", "P06", "P05"]),
])
def test_rankings_and_oracle(index, case, top3, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "must-not-be-used")
    sent = []

    def capture(request):
        assert request.url.host == "offline.invalid"
        payload = json.loads(request.content)
        assert payload["response_format"]["json_schema"]["strict"] is True
        assert "tools" not in payload
        prompt = json.loads(payload["messages"][0]["content"])
        assert set(prompt) == {"instructions", "request", "passages"}
        assert prompt["request"] == question(case)
        sent.append([d["id"] for d in prompt["passages"]])
        return offline_completion(request)

    graph = build_graph(index, make_model(responder=capture))
    first, three, oracle = [run_trial(graph, case, k) for k in [1, 3, None]]
    assert sent == [top3[:1], top3, list(GOLD[case].ids)]
    assert first["scores"]["task_pass"] is (case in {"single", "missing"})
    assert all(t["scores"]["context_pass"] for t in (first, three, oracle))
    assert three["scores"]["task_pass"] and oracle["scores"]["task_pass"]
    assert oracle["scores"]["recall"] is oracle["scores"]["precision"] is None
    if case == "missing":
        assert first["scores"]["recall"] is first["scores"]["precision"] is None
        assert three["diagnosis"] == "correct_abstention"
    else:
        assert three["scores"]["recall"] == 1
        assert three["scores"]["precision"] == len(GOLD[case].ids)/3
    if case == "two_sources":
        assert first["scores"]["recall"] == 0.5
        assert first["diagnosis"] == "retrieval_miss"
        assert first["scores"]["grounded"] is first["scores"]["numeric"] is None


def answer(margin, ids, driver=""):
    return json.dumps(dict(status="answered", margin=margin, citations=ids, driver=driver))


@pytest.mark.parametrize("case,k,raw,diagnosis,numeric,seen,grounded", [
    ("same_margin", 1, answer("20%", ["P13"]), "unsupported_answer", True, True, False),
    ("same_margin", 1, answer("20%", ["P02"]), "unsupported_answer", True, False, False),
    ("same_margin", 3, answer("20%", ["P13"]), "wrong_citation", True, True, False),
    ("single", 3, answer("20%", ["invented"]), "wrong_citation", True, False, False),
    ("single", 3, answer("20%", ["P01", "P01"]), "wrong_citation", True, True, False),
    ("loss", 3, answer("5%", ["P05"]), "wrong_number", False, True, False),
    ("two_sources", 3, answer("17%", ["P03","P04"], "Lower sales."),
     "unsupported_claim", True, True, False),
    ("missing", 3, answer("28%", ["P10"]), "unsupported_answer", None, True, False),
    ("single", 1, "unstructured", "bad_format", None, None, None),
    ("single", 1, '{"status":"insufficient_evidence","margin":"20%","driver":"","citations":[]}',
     "bad_format", None, None, None),
    ("single", 1, '{"status":"insufficient_evidence","margin":"","driver":"","citations":[]}',
     "missed_answer", None, None, None),
])
def test_failure_diagnostics(index, case, k, raw, diagnosis, numeric, seen, grounded):
    hits = index.search(question(case)["question"], k)
    scores, label = grade(case, hits, raw, k)
    assert not scores["task_pass"] and not scores["context_pass"]
    assert label == diagnosis
    assert scores["numeric"] is numeric
    assert scores["citations_seen"] is seen
    assert scores["grounded"] is grounded


def test_wrong_support_despite_correct_ids_and_number(index):
    hits = [dict(index.docs["P01"], text="Revenue 150. Operating income 15.")]
    scores, label = grade("single", hits, answer("20%", ["P01"]), 1)
    assert scores["citations_correct"] and scores["numeric"] and not scores["grounded"]
    assert label == "unsupported_claim"


def test_metrics_exclude_missing_labels_and_http_errors(index):
    graph = build_graph(index, make_model(responder=offline_completion))
    rows = [dict(context="k1", execution="OK", **run_trial(graph, case, 1)["scores"])
            for case in CASES]
    rows.append(dict(context="k3", execution="API_ERROR"))
    m = summarize(rows)
    assert m["attempted"] == 6 and m["graph_completed"] == 5
    assert m["k1_recall"] == .375 and m["k1_precision"] == .5
    assert m["k1_task_pass"] == .4 and m["k1_context_pass"] == 1
    assert "k3_task_pass" not in m


def test_live_request_exposes_only_retrieved_text(index, monkeypatch):
    def intercept(self, request, **kwargs):
        assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "mistral-small-2603"
        assert payload["response_format"]["type"] == "json_schema"
        assert "P03" not in str(payload) and "17%" not in str(payload)
        response = offline_completion(request)
        response.request = request
        return response

    monkeypatch.setattr(httpx.Client, "send", intercept)
    result = run_trial(build_graph(index, make_model("dummy")), "two_sources", 1)
    assert result["diagnosis"] == "retrieval_miss"
