"""Hand-labelled references and post-run checks. No judge or model calls."""
import json
import re
from typing import NamedTuple

from e2_search import question


class Reference(NamedTuple):
    ids: tuple[str, ...]
    margin: str
    driver: str = ""


GOLD = {
    "single": Reference(("P01",), "20%"),
    "two_sources": Reference(("P03", "P04"), "17%", "Higher freight costs reduced operating margin."),
    "same_margin": Reference(("P02",), "20%"),
    "loss": Reference(("P05",), "-5%"),
    "missing": Reference((), ""),
}

RUBRIC = {
    "recall": "Fraction of all required passages returned at this cutoff.",
    "precision": "Fraction of the k slots containing required passages.",
    "complete": "Every passage needed for an answer was retrieved.",
    "format_ok": "Reply follows the answer or abstention contract.",
    "abstained": "Model returned an explicit empty insufficient-evidence response.",
    "numeric": "The margin matches the hand-labelled reported margin.",
    "driver_ok": "The driver matches the requested quote or is empty when not requested.",
    "citations_seen": "Every cited ID occurred in the retrieved passages.",
    "citations_correct": "Citations match the required source IDs exactly, without duplicates.",
    "grounded": "The cited, retrieved evidence supports the margin and driver for this issuer and period.",
    "context_pass": "Answer correctly with complete evidence, otherwise abstain.",
    "task_pass": "Resolve the question correctly or abstain when the corpus lacks an answer.",
}


def parse_reply(raw):
    try:
        reply = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(reply, dict) or set(reply) != {"status", "margin", "driver", "citations"}:
        return None
    if not all(isinstance(reply[k], str) for k in ("status", "margin", "driver")):
        return None
    ids = reply["citations"]
    if not isinstance(ids, list) or not all(isinstance(x, str) and x.strip() for x in ids):
        return None
    if reply["status"] == "insufficient_evidence":
        return reply if not (ids or reply["margin"] or reply["driver"]) else None
    if reply["status"] == "answered" and re.fullmatch(r"-?[0-9]+%", reply["margin"]):
        return reply
    return None


def supported(request, reply, cited):
    """Check the claim against the cited text, independently of the answer key."""
    if any(d["issuer"] != request["issuer"] or d["period"] != request["period"] for d in cited):
        return False
    filings = [d for d in cited if d["kind"] == "filing"]
    notes = [d["text"] for d in cited if d["kind"] == "note"]
    if len(filings) != 1 or len(filings) + len(notes) != len(cited):
        return False
    match = re.search(r"Revenue (\d+)\. Operating income (-?\d+)\.", filings[0]["text"])
    if not match or not int(match[1]):
        return False
    margin = f"{int(match[2]) / int(match[1]):.0%}"
    if request["need_driver"]:
        return margin == reply["margin"] and notes == [reply["driver"]]
    return margin == reply["margin"] and not notes and not reply["driver"]


def grade(case, hits, raw, k):
    """k=None identifies the oracle control. Missing labels and inapplicable checks stay blank."""
    gold = GOLD[case]
    docs = {d["id"]: d for d in hits}
    relevant = set(gold.ids)
    found = len(relevant.intersection(docs))
    complete = bool(relevant) and found == len(relevant)
    scores = dict.fromkeys(RUBRIC)
    if relevant and k is not None:
        scores.update(recall=found / len(relevant), precision=found / k)
    if relevant:
        scores["complete"] = complete

    reply = parse_reply(raw)
    scores.update(format_ok=reply is not None, context_pass=False, task_pass=False)
    if reply is None:
        return scores, "bad_format"
    scores["abstained"] = reply["status"] == "insufficient_evidence"
    if scores["abstained"]:
        scores.update(context_pass=not complete, task_pass=not relevant)
        if not relevant:
            return scores, "correct_abstention"
        return scores, "missed_answer" if complete else "retrieval_miss"

    ids = reply["citations"]
    seen = bool(ids) and all(i in docs for i in ids)
    scores.update(
        numeric=reply["margin"] == gold.margin if relevant else None,
        driver_ok=reply["driver"] == gold.driver if relevant else None,
        citations_seen=seen,
        citations_correct=bool(ids) and len(ids) == len(relevant) and set(ids) == relevant,
        grounded=seen and supported(question(case), reply, [docs[i] for i in ids]),
    )
    if not complete:
        return scores, "unsupported_answer"
    if not scores["citations_correct"]:
        return scores, "wrong_citation"
    if not scores["numeric"]:
        return scores, "wrong_number"
    if not scores["driver_ok"] or not scores["grounded"]:
        return scores, "unsupported_claim"
    scores.update(context_pass=True, task_pass=True)
    return scores, "answered"
