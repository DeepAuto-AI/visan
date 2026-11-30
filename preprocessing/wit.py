"""WIT preprocessor: the raw JSON files of WIT (github.com/jinkwan1115/WhatIfTSF) to
data/wit/wit_v1.jsonl and data/wit/splits.json.

Raw layout:
    <raw-dir>/{Domain}/{domain}-task{1,2,3}.json
    task1 = short_term, task2 = long_term, task3 = counterfactual

Each raw sample gives one record with its first scenario (data.future_outlook_text[0]); the
other scenarios are kept in `alt_scenarios`.

Usage (from the repository root)::
    python -m preprocessing.wit --raw-dir <path to the WIT data folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DOMAINS = ["Economy", "Energy", "Politics", "Society"]
TASK_FILES = {
    "short_term": "task1",
    "long_term": "task2",
    "counterfactual": "task3",
}


def _expand_sample(raw: dict, domain: str, task: str, base_idx: int) -> list[dict]:
    data = raw["data"]
    ans = raw["answer"]
    history = data["history_timeseries"]
    hctx = data.get("historical_context_text", [])
    scenarios = data["future_outlook_text"]
    horizon = data["prediction_horizon"]
    gt = ans.get("future_timeseries") or ans.get("full_future_timeseries")
    trend = ans.get("trend")

    if not scenarios:
        return []
    return [{
        "sample_id": f"{domain}_{task}_{base_idx:04d}",
        "domain": domain,
        "task": task,
        "history": history,
        "historical_context": hctx,
        "scenario": scenarios[0],
        "alt_scenarios": scenarios[1:],
        "gt_future": gt,
        "gt_horizon": horizon,
        "gt_trend": trend,
    }]


def preprocess(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wit_v1.jsonl"
    splits: dict[str, list[str]] = {"test": []}

    with out_path.open("w") as f:
        for domain in DOMAINS:
            for task, tfile in TASK_FILES.items():
                p = raw_dir / domain / f"{domain.lower()}-{tfile}.json"
                if not p.exists():
                    raise FileNotFoundError(p)
                raw = json.load(p.open())
                for i, sample in enumerate(raw):
                    for rec in _expand_sample(sample, domain, task, i):
                        f.write(json.dumps(rec) + "\n")
                        splits["test"].append(rec["sample_id"])

    (out_dir / "splits.json").write_text(json.dumps(splits))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "wit"))
    args = ap.parse_args()
    preprocess(Path(args.raw_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
