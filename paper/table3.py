"""Table 3: the attention diagnostic of the open-weight MLLMs on WIT (Section 5.3, Appendix D).

Reads the attention captures of experiments/attention.py and the paired runs of
experiments/drift.py (no inference). For each model and probed v in {1, 50, 100, 200, 400, 720},
on the 400 WIT samples of visan.data.drift_samples (seed 0), it computes the concentration
c(v) = m(v) T(v) / |S| (m(v) the layer-averaged attention mass on the |S| scenario tokens at the
last query position, T(v) the tokens in context) and the within-v Spearman correlation between
c(v) and |Delta_v|, with average ranks for ties and a 95 % bootstrap CI over samples (B = 1,000).
The decision rule of Section 5.3:
REJECTED if at least three v have rho < -0.3 with the CI below zero, SUPPORTED if at least three
CIs straddle zero, INCONCLUSIVE otherwise. Writes results/tables/attention.tex (the tabular body)
and prints, for Appendix D, the sample counts, the share of tied zero drift, and the correlations
of the raw mass m(v) and of the uniform share |S| / T(v) with |Delta_v|.

Usage (from the repository root)::
    python -m paper.table3
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import rankdata

from visan.config import RESULTS
from visan.data import drift_samples
from visan.runs import capture_path, load_values, run_path

TABLE = RESULTS / "tables" / "attention.tex"
MODELS = [  # (model config, name in the paper)
    ("llama4_scout", "Llama-4-Scout"),
    ("qwen3_5_122b_a10b", "Qwen3.5"),
    ("exaone4_5_33b", "EXAONE-4.5"),
]
PROBED_V = [1, 50, 100, 200, 400, 720]
B = 1000


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation with average ranks for ties."""
    rx, ry = rankdata(x) - (len(x) + 1) / 2, rankdata(y) - (len(y) + 1) / 2
    d = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    return float(np.sum(rx * ry) / d) if d > 0 else float("nan")


def collect(model: str, sample_ids: list[str]) -> dict:
    """{v: array of (c(v), |Delta_v|, m(v), |S| / T(v))} over the samples whose two runs reach v,
    in sorted sample order."""
    rows: dict = {v: [] for v in PROBED_V}
    for sid in sorted(sample_ids):
        capture = capture_path(model, sid)
        y_s, y_n = (load_values(run_path("drift", model, sid, 0, c)) for c in ("S", "N"))
        if not capture.exists() or y_s is None or y_n is None:
            continue
        rec = json.loads(capture.read_text())
        for probe in rec.get("per_v", []):
            v = int(probe.get("value_index", -1))
            if v not in rows or not probe.get("available") or not probe.get("per_layer_mass"):
                continue
            delta = abs(y_s[v - 1] - y_n[v - 1])
            if not np.isfinite(delta):
                continue
            start, end = probe.get("scenario_span") or [0, 0]
            mass = float(np.mean(probe["per_layer_mass"]))
            share = max(1, end - start) / int(probe["seq_len_total"])
            rows[v].append((mass / share, float(delta), mass, share))
    return {v: np.asarray(r, dtype=float) for v, r in rows.items()}


def correlations(rows: dict) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for v in PROBED_V:
        c, d = rows[v][:, 0], rows[v][:, 1]
        boots = [spearman(c[i], d[i]) for i in (rng.integers(0, len(c), len(c)) for _ in range(B))]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out[v] = (spearman(c, d), float(lo), float(hi), len(c), float(np.mean(d == 0)))
    return out


def outcome(cor: dict) -> str:
    strong = sum(rho < -0.3 and hi < 0 for rho, _, hi, _, _ in cor.values())
    straddle = sum(lo < 0 < hi for _, lo, hi, _, _ in cor.values())
    return "rejected" if strong >= 3 else ("supported" if straddle >= 3 else "inconclusive")


def main() -> None:
    sample_ids = [s["sample_id"] for s in drift_samples()]
    results = {}
    for model, name in MODELS:
        data = collect(model, sample_ids)
        cor = results[name] = correlations(data)
        print(f"\n=== {name}: {outcome(cor)}")
        for v, (rho, lo, hi, n, zero) in cor.items():
            raw, share = (spearman(data[v][:, k], data[v][:, 1]) for k in (2, 3))
            print(f"  v={v:>3}: n={n}  rho={rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  share of zero drift {zero:.2f}"
                  f"  rho of raw mass {raw:+.3f}  rho of uniform share {share:+.3f}")
    head = (r"$\boldsymbol{v}$ & " + " & ".join(rf"\textbf{{{name}}}" for _, name in MODELS)
            + r" \\ \midrule")
    rows = [f"${v}$ & " + " & ".join(
        f"${results[name][v][0]:.3f}$~[${results[name][v][1]:.3f}$, ${results[name][v][2]:.3f}$]"
        for _, name in MODELS) + r" \\" for v in PROBED_V]
    last = r"\midrule" + "\nOutcome & " + " & ".join(
        rf"\textsc{{{outcome(results[name])}}}" for _, name in MODELS) + r" \\ \bottomrule"
    body = "\n".join([r"\begin{tabular}{@{}lccc@{}}", r"\toprule", head, *rows, last, r"\end{tabular}"])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(body + "\n")
    print("\n" + body)


if __name__ == "__main__":
    main()
