"""Frozen synthetic passages and deterministic lexical search for E2."""
import json
from pathlib import Path
import re
import sqlite3

CORPUS = Path(__file__).with_name("e2_corpus.json")
# The prompt and the query come only from the question, never the relevance labels.
CASES = {
    "single": ("ACME", "2025-Q2", False),
    "two_sources": ("ACME", "2025-Q3", True),
    "same_margin": ("ACME", "2025-Q1", False),
    "loss": ("ACME", "2025-Q4", False),
    "missing": ("NOVA", "2025-Q4", False),
}


def question(case):
    issuer, period, driver = CASES[case]
    text = f"What was {issuer}'s reported operating margin for {period}?"
    if driver:
        text += " Quote the management note explaining the decline."
    return {"issuer": issuer, "period": period, "need_driver": driver, "question": text}


class Index:
    def __init__(self):
        self.docs = {d["id"]: d for d in json.loads(CORPUS.read_text(encoding="utf-8"))}
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, body)")
        self.conn.executemany("INSERT INTO passages VALUES (?, ?)", [
            (doc["id"], " ".join(doc[k] for k in ("issuer", "period", "kind", "text")))
            for doc in self.docs.values()
        ])

    def search(self, query, k):
        # Quote individual terms so punctuation cannot introduce FTS operators.
        terms = dict.fromkeys(re.findall(r"[a-z0-9]+", query.lower()))
        if not terms or k < 1:
            return []
        expr = " OR ".join(f'"{term}"' for term in terms)
        rows = self.conn.execute(
            "SELECT id FROM passages WHERE passages MATCH ? ORDER BY bm25(passages), id LIMIT ?",
            (expr, k),
        )
        return [self.docs[row[0]] for row in rows]

    def close(self):
        self.conn.close()
