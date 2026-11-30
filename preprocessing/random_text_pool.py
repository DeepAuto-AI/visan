"""The held-out random-text pool of Appendix C: data/wit/random_text_pool.json.

The pool is held-out WIT economy news, disjoint from the test set: the historical-context items
of WIT's Economy samples in the short-term and counterfactual tasks, minus every text that also
appears in a long-term sample (the long-term task is the test set). It is shuffled with seed 42.

Usage (from the repository root, after preprocessing.wit)::
    python -m preprocessing.random_text_pool
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 42
WIT = Path(__file__).resolve().parents[1] / "data" / "wit"


def context_items(row: dict) -> list[str]:
    return [c.lstrip("-•* \t").strip() for c in (row.get("historical_context") or []) if c.strip()]


def build_pool(wit_dir: Path = WIT) -> Path:
    rows = [json.loads(line) for line in (wit_dir / "wit_v1.jsonl").open() if line.strip()]
    test: set[str] = set()
    for r in rows:
        if r["task"] == "long_term":
            test.update(context_items(r))
            test.update(s.strip() for s in [r["scenario"], *(r.get("alt_scenarios") or [])])
    pool = sorted({x for r in rows if r["domain"] == "Economy"
                   and r["task"] in ("short_term", "counterfactual") for x in context_items(r)} - test)
    random.Random(SEED).shuffle(pool)
    out = wit_dir / "random_text_pool.json"
    out.write_text(json.dumps({
        "source": "historical-context items of WIT Economy samples, short-term and "
                  "counterfactual tasks, excluding every text of a long-term sample",
        "seed": SEED, "n": len(pool), "items": pool}, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    build_pool()
