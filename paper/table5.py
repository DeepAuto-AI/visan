"""Table 5: perturbation at re-injection boundaries (Section 5.4).

Reads the runs of experiments/reinjection.py, with the true scenario and with random text (no
inference). For each run, |Delta| = |y_S - y_N| at every step, and with k = 20:
  level  the median |Delta| at the first step after each boundary (steps jk + 1, j >= 1);
  jump   the median over boundaries of |Delta_{jk+1}| - |Delta_{jk}|.
For each model and condition, the table gives the median over samples and seeds with a 95 % CI
from a hierarchical bootstrap (B = 1,000), and the difference row gives the median of true
scenario minus random text over the (sample, seed) pairs where both are defined.
Writes results/boundary_statistics.json and results/tables/boundary.tex (the tabular body).

Usage (from the repository root)::
    python -m paper.table5
"""
from __future__ import annotations

import json

import numpy as np

from visan.config import RESULTS
from visan.data import SEEDS, drift_samples
from visan.metrics import bootstrap_median_ci
from visan.runs import load_values, run_path

K = 20
MODELS = [("llama4_scout", "Llama-4-Scout"), ("qwen3_5_122b_a10b", "Qwen3.5"),
          ("exaone4_5_33b", "EXAONE-4.5")]
CONDITIONS = {"true": "reinjection", "rand": "random_text"}  # condition -> experiment
STATS = RESULTS / "boundary_statistics.json"
TABLE = RESULTS / "tables" / "boundary.tex"


def drift(model: str, sid: str, seed: int, condition: str) -> np.ndarray | None:
    """|Delta| at every step of a paired run (d[i] = |Delta_{i+1}|)."""
    y_s, y_n = (load_values(run_path(CONDITIONS[condition], model, sid, seed, c)) for c in ("S", "N"))
    if y_s is None or y_n is None:
        return None
    n = min(y_s.size, y_n.size)
    return np.abs(y_s[:n] - y_n[:n])


def boundary_jump(d: np.ndarray) -> float:
    """Median over boundaries of d[jk] - d[jk - 1] (after minus before), j >= 1."""
    jumps = [float(d[j * K] - d[j * K - 1]) for j in range(1, (d.size - 1) // K + 1)
             if np.isfinite(d[j * K - 1]) and np.isfinite(d[j * K])]
    return float(np.median(jumps)) if jumps else float("nan")


def boundary_level(d: np.ndarray) -> float:
    """Median |Delta| at the first steps after the boundaries (positions jk, j >= 1)."""
    levels = [float(d[j * K]) for j in range(1, (d.size - 1) // K + 1) if np.isfinite(d[j * K])]
    return float(np.median(levels)) if levels else float("nan")


def statistics() -> dict:
    samples = drift_samples()
    report: dict = {}
    for model, _ in MODELS:
        rows = {m: {c: [] for c in CONDITIONS} for m in ("jump", "level")}
        for s in samples:
            for seed in SEEDS:
                for c in CONDITIONS:
                    d = drift(model, s["sample_id"], seed, c)
                    nan = float("nan")
                    rows["jump"][c].append((s["sample_id"], seed, nan if d is None else boundary_jump(d)))
                    rows["level"][c].append((s["sample_id"], seed, nan if d is None else boundary_level(d)))
        report[model] = {}
        for metric in ("jump", "level"):
            agg = {c: bootstrap_median_ci([r for r in rows[metric][c] if np.isfinite(r[2])], seed=1234)
                   for c in CONDITIONS}
            paired = [(a[0], a[1], a[2] - b[2]) for a, b in zip(rows[metric]["true"], rows[metric]["rand"])
                      if np.isfinite(a[2]) and np.isfinite(b[2])]
            report[model][metric] = {"true": agg["true"], "rand": agg["rand"],
                                     "diff": bootstrap_median_ci(paired, seed=5678)}
    return report


def num(x: float, sign: bool = True) -> str:
    """A number for LaTeX math: two decimals, or thousands with a group separator."""
    if abs(x) >= 100:
        return f"{x:+,.0f}".replace(",", "{,}") if sign else f"{x:,.0f}".replace(",", "{,}")
    return f"{x:+.2f}" if sign else f"{x:.2f}"


def table(b: dict) -> str:
    rows = []
    for metric, mlabel in (("level", "Level"), ("jump", "Jump")):
        for k, (cond, clabel) in enumerate((("true", "True Scenario"), ("rand", "Random Text"),
                                             ("diff", "Difference"))):
            sign = cond == "diff"
            cells = [r"$%s$~[$%s$, $%s$]" % (num(x["median"], sign), num(x["ci_low"], sign),
                                              num(x["ci_high"], sign))
                     for x in (b[model][metric][cond] for model, _ in MODELS)]
            lead = mlabel if k == 0 else ""
            rows.append(f"{lead} & {clabel} & " + " & ".join(cells) + r" \\")
        if metric == "level":
            rows.append(r"\midrule")
    head = "& & " + " & ".join(r"\textbf{%s}" % name for _, name in MODELS) + r" \\ \midrule"
    return "\n".join([r"\begin{tabular}{@{}llccc@{}}", r"\toprule", head, *rows,
                      r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    b = statistics()
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(b, indent=2))
    for model, name in MODELS:
        for metric in ("level", "jump"):
            x = b[model][metric]
            print(f"{name:14s} {metric:5s} true {x['true']['median']:.3f} (n={x['true']['n']})  "
                  f"random {x['rand']['median']:.3f} (n={x['rand']['n']})  "
                  f"difference {x['diff']['median']:+.3f} [{x['diff']['ci_low']:+.3f}, "
                  f"{x['diff']['ci_high']:+.3f}] (n={x['diff']['n']})")
    body = table(b)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
