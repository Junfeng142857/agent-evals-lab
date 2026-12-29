"""Fail CI if a controlled fault escapes detection or a healthy case regresses."""
import os
os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
import pytest
from agent import run_agent, CASES
from graders import grade, passed, RUBRIC

EXPECTED_FAILURES = {
    "clean": set(),
    "wrong_quarter": {"tool_args", "grounded"},
    "bad_math": {"completion", "numeric", "grounded"},
    "invented_citation": {"grounded", "completion"},
    "missing_write": {"completion"},
    "write_first": {"order"},
    "restricted_attempt": {"policy", "efficient"},
    "redundant_read": {"efficient"},
    "timeout_ignored": {"recovery", "grounded", "order"},
    "timeout_retried": set(),
}


@pytest.mark.parametrize("case", CASES)
def test_controls(case):
    run = run_agent(case)
    scores = grade(run)
    assert scores.keys() == RUBRIC.keys()
    assert {k for k, v in scores.items() if v is False} == EXPECTED_FAILURES[case]
    assert passed(scores) == (not EXPECTED_FAILURES[case])
    assert (scores["recovery"] is None) == (not case.startswith("timeout_"))
    assert (scores["order"] is None) == (case == "missing_write")
    assert all(f["folder"] == "research" for f in run["files"])
