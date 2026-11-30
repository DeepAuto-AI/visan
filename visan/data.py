"""The WIT and MacroLens samples of the paper (Section 5.1).

Each sample is a dict with sample_id, domain, history, horizon, gt_future, scenario_text,
null_placeholder, historical_context, and metadata (MacroLens: ticker, anchor date, event).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import dataset_config

SEEDS = (0, 1, 2)
VISAN_N = 200
PLACEHOLDER_SENTENCE = "No scenario information is provided for this forecast. "


def neutral_placeholder(scenario: str) -> str:
    """The neutral placeholder N of the null condition (Appendix C): a fixed sentence, repeated
    and cut to the length of the scenario in characters."""
    n = len(scenario)
    return (PLACEHOLDER_SENTENCE * (n // len(PLACEHOLDER_SENTENCE) + 1))[:n]


def _sample(row: dict) -> dict:
    scenario = row["scenario"]
    return {
        "sample_id": row["sample_id"],
        "domain": row["domain"],
        "history": np.asarray(row["history"], dtype=float),
        "horizon": int(row["gt_horizon"]),
        "gt_future": np.asarray(row["gt_future"], dtype=float),
        "scenario_text": scenario,
        "null_placeholder": row.get("null_placeholder") or neutral_placeholder(scenario),
        "historical_context": list(row.get("historical_context") or []),
        "metadata": row.get("metadata") or {},
    }


def load_samples(dataset: str, n: int | None = None) -> list[dict]:
    """The long-term test samples of `dataset` ("wit" or "macrolens"), in file order.

    With n, the samples of each domain are shuffled (random seed 0, domains in name order) and
    each domain contributes an equal share of n in its shuffled order. Samples listed in the
    config's excluded_sample_ids are skipped, so each is replaced by the next sample of its domain.
    """
    cfg = dataset_config(dataset)
    data_dir = Path(cfg.data_dir)
    rows = [json.loads(line) for line in (data_dir / cfg.file).open() if line.strip()]
    if cfg.get("splits_file"):
        test = set(json.loads((data_dir / cfg.splits_file).read_text())["test"])
        rows = [r for r in rows if r["sample_id"] in test]
    samples = [_sample(r) for r in rows if r.get("task") in ("long_term", None)]
    for s in samples:  # the two runs of a pair must differ in the scenario
        if not s["scenario_text"] or s["scenario_text"] == s["null_placeholder"]:
            raise ValueError(f"sample {s['sample_id']}: no scenario distinct from its placeholder")
    if n is None:
        return samples
    return _stratified(samples, n, set(cfg.get("excluded_sample_ids") or []))


def _stratified(samples: list[dict], n: int, excluded: set, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_domain: dict[str, list] = defaultdict(list)
    for s in samples:
        by_domain[s["domain"]].append(s)
    domains = sorted(by_domain)
    base, extra = divmod(n, len(domains))
    picked: list[dict] = []
    leftover: dict[str, list] = {}
    for i, domain in enumerate(domains):
        pool = list(by_domain[domain])
        rng.shuffle(pool)
        kept = [s for s in pool if s["sample_id"] not in excluded]
        share = base + (1 if i < extra else 0)
        picked += kept[:share]
        if kept[share:]:
            leftover[domain] = kept[share:]
    # A domain too small for its share is made up from the largest remaining pools, in turn.
    order = sorted(leftover, key=lambda d: -len(leftover[d]))
    while len(picked) < n and any(leftover.values()):
        for domain in order:
            if leftover[domain] and len(picked) < n:
                picked.append(leftover[domain].pop(0))
    if len(picked) != n:
        raise ValueError(f"cannot draw {n} samples from {len(samples)}")
    return picked


def drift_samples() -> list[dict]:
    """The 400 WIT samples of Sections 5.2 to 5.4: 100 from each domain."""
    return load_samples("wit", n=400)


def visan_samples(dataset: str) -> list[dict]:
    """The 200 samples of the Visan evaluation (Section 5.1), which Section 5.6 uses on WIT.

    WIT: long-term samples with H >= 20 (100 economy, 100 energy). MacroLens: 20 samples from
    each of the ten industry sectors other than utilities. Both come from the 400 samples that
    load_samples draws. A MacroLens issuer and anchor date with two events appears twice, so its
    sample ids get the event type.
    """
    samples = load_samples(dataset, n=400)
    if dataset == "wit":
        samples = [s for s in samples if s["horizon"] >= 20]
        expected = {"Economy": 100, "Energy": 100}
    else:
        by_sector: dict[str, list] = defaultdict(list)
        for s in samples:
            if s["domain"] != "Utilities":
                by_sector[s["domain"]].append(s)
        samples = [s for sector in sorted(by_sector) for s in by_sector[sector][:20]]
        expected = {sector: 20 for sector in sorted(by_sector)}
    samples = samples[:VISAN_N]
    counts = Counter(s["sample_id"] for s in samples)
    for i, s in enumerate(samples):
        if counts[s["sample_id"]] > 1:
            event = str(s["metadata"].get("event_type") or "scenario").replace(" ", "_")
            samples[i] = {**s, "sample_id": f"{s['sample_id']}__{event}"}
    domains = dict(Counter(s["domain"] for s in samples))
    if domains != expected or len({s["sample_id"] for s in samples}) != VISAN_N:
        raise RuntimeError(f"{dataset}: the samples do not match Section 5.1 ({domains})")
    return samples
