"""Table 2 and Figure 2: scenario drift of the open-weight MLLMs on WIT (Section 5.2).

Reads the saved paired runs of experiments/drift.py (no inference).
Each trajectory holds 720 values, with NaN where a value did not parse or the token budget ran
out. A paired run is complete when both trajectories are finite at all 720 steps. Runs that stop
early drift more, so a median over all runs falls at the last horizons as they drop out; the
fits therefore use complete runs only, the same runs at every horizon.

For each model, on the 400 WIT samples of visan.data.drift_samples (100 from each domain, with
the sample replacement) and seeds 0-2, at the eleven probed horizons:
  - the median |Delta_h| with a 95 % band;
  - the least-squares slope and the quadratic curvature of the medians;
  - the NLLS fit of Theorem 1's closed form U_h = eps (1 - L^h) / (1 - L), with L free on both
    sides of one;
with 95 % CIs from a hierarchical bootstrap (B = 1,000, outer over samples, inner over seeds).
A second pass repeats the slope, curvature, and fit over all paired runs at the horizons up to
600 and only prints them. Writes results/tables/drift_fits.tex (the tabular body of Table 2) and
results/figures/figure2_drift.pdf.

Usage (from the repository root)::
    python -m paper.table2_figure2
"""
from __future__ import annotations

import math
import warnings

import matplotlib
import numpy as np
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper import style
from visan.config import RESULTS
from visan.data import SEEDS, drift_samples
from visan.runs import load_values, run_path

TABLE = RESULTS / "tables" / "drift_fits.tex"
OUT = RESULTS / "figures" / "figure2_drift.pdf"
MODELS = [  # (model config, name in the paper, color)
    ("llama4_scout", "Llama-4-Scout", "#1f77b4"),
    ("qwen3_5_122b_a10b", "Qwen3.5", "#ff7f0e"),
    ("exaone4_5_33b", "EXAONE-4.5", "#2ca02c"),
]
GRID = np.array([1, 10, 30, 50, 100, 200, 300, 400, 500, 600, 720], dtype=float)
B = 1000
warnings.filterwarnings("ignore", category=RuntimeWarning)


def envelope(h, eps: float, log_l: float):
    """eps * sum_{i<h} L^i with log_l = ln L, continuous across L = 1."""
    if abs(log_l) < 1e-12:
        return eps * h
    return eps * np.expm1(h * log_l) / np.expm1(log_l)


def fit_envelope(h, y) -> tuple[float, float]:
    """NLLS of y on the closed form with L > 0 free; returns (eps, L)."""
    best = None
    for log_l0 in (-3e-3, -1e-4, 0.0, 1e-4):
        r = least_squares(lambda p: envelope(h, p[0], p[1]) - y,
                          x0=[max(y[1] / h[1], 1e-6), log_l0],
                          bounds=([0.0, -0.5], [np.inf, 0.05]), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    return float(best.x[0]), float(math.exp(best.x[1]))


def summary(h, y) -> dict:
    eps, L = fit_envelope(h, y)
    return {"slope": float(np.polyfit(h, y, 1)[0]), "curv": float(np.polyfit(h, y, 2)[0]),
            "eps": eps, "L": L}


def medians(runs: list[np.ndarray], grid) -> np.ndarray:
    """Median |Delta_h| at each grid horizon over the runs with a finite value there."""
    m = np.stack([r[(grid - 1).astype(int)] for r in runs])
    return np.nanmedian(m, axis=0)


def bootstrap(by_sample: dict, grid) -> dict:
    """Hierarchical bootstrap: samples with replacement, then runs within each sample."""
    rng = np.random.default_rng(0)
    sids = sorted(by_sample)
    out = {k: [] for k in ("slope", "curv", "eps", "L", "med")}
    for _ in range(B):
        runs = []
        for i in rng.integers(0, len(sids), len(sids)):
            pool = by_sample[sids[i]]
            runs += [pool[j] for j in rng.integers(0, len(pool), len(pool))]
        y = medians(runs, grid)
        for k, v in summary(grid, y).items():
            out[k].append(v)
        out["med"].append(y)
    return out


def ci(v) -> tuple[float, float]:
    return tuple(np.percentile(np.asarray(v, dtype=float), [2.5, 97.5]))


def load_runs(model: str, sample_ids: list[str]) -> dict:
    """{(sample, seed): |y_S - y_N|} of the paired runs, NaNs kept, samples in sorted order."""
    runs = {}
    for sid in sorted(sample_ids):
        for seed in SEEDS:
            y_s, y_n = (load_values(run_path("drift", model, sid, seed, c)) for c in ("S", "N"))
            if y_s is not None and y_n is not None:
                runs[(sid, seed)] = np.abs(y_s - y_n)
    return runs


def analyse(runs: dict, grid) -> dict:
    by_sample: dict = {}
    for (sid, _), d in runs.items():
        by_sample.setdefault(sid, []).append(d)
    y = medians(list(runs.values()), grid)
    boot = bootstrap(by_sample, grid)
    lo, hi = np.percentile(np.stack(boot["med"]), [2.5, 97.5], axis=0)
    return {"n_runs": len(runs), "n_samples": len(by_sample), "median": y, "lo": lo, "hi": hi,
            **summary(grid, y), **{f"{k}_ci": ci(boot[k]) for k in ("slope", "curv", "eps", "L")}}


def cell(value: float, interval: tuple[float, float], digits: int) -> str:
    f = f"{{:.{digits}f}}"
    return (r"\ci{$" + f.format(value) + r"$}{[" + f.format(interval[0]) + ", "
            + f.format(interval[1]) + "]}")


def write_table(results: dict) -> None:
    rows = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            r"\textbf{Model} & \textbf{Complete Runs} & \textbf{Linear Slope} & "
            r"$\boldsymbol{\widehat\epsilon_{\max}}$ & $\boldsymbol{\widehat L}$ \\ \midrule"]
    for _, name, _ in MODELS:
        r = results[name]
        rows.append(f"{name} & ${r['n_runs']:,}$".replace(",", "{,}") + " & "
                    + " & ".join([cell(r["slope"], r["slope_ci"], 3), cell(r["eps"], r["eps_ci"], 3),
                                  cell(r["L"], r["L_ci"], 4)]) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(rows) + "\n")
    print("\n" + "\n".join(rows))


def draw(results: dict) -> None:
    style.apply(size=7)
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
    })
    fig, ax = plt.subplots(figsize=(2.5, 1.92))
    hh = np.linspace(1, 720, 300)
    for _, name, color in MODELS:
        r = results[name]
        ax.fill_between(GRID, r["lo"], r["hi"], color=color, alpha=0.13, lw=0)
        ax.plot(GRID, r["median"], color=color, lw=1.2, marker="o", ms=2.4, label=name)
        ax.plot(hh, envelope(hh, r["eps"], math.log(r["L"])), color=color, lw=0.8,
                ls=(0, (3, 1.5)))
    ax.set_xlim(0, 730)
    ax.set_ylim(-3, 1.04 * max(float(np.max(r["hi"])) for r in results.values()))
    ax.set_xlabel("Horizon $h$ (Steps)", labelpad=1.5)
    ax.set_ylabel(r"Median $|\Delta_h|$", labelpad=1.5)
    ax.grid(color="0.92", lw=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2,
              labelspacing=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0)  # no white margin, so the top aligns with the text


def main() -> None:
    sample_ids = [s["sample_id"] for s in drift_samples()]
    results = {}
    for model, name, _ in MODELS:
        runs = load_runs(model, sample_ids)
        complete = {k: d for k, d in runs.items() if np.all(np.isfinite(d))}
        counts = [int(sum(np.isfinite(d[int(h) - 1]) for d in runs.values())) for h in GRID]
        r = results[name] = analyse(complete, GRID)
        print(f"\n=== {name}: {len(runs)} paired runs, {len(complete)} complete over "
              f"{r['n_samples']} samples; runs with a value at {GRID.astype(int).tolist()}: {counts}")
        for label, s in (("complete runs, h <= 720", r),
                         ("all runs, h <= 600", analyse(runs, GRID[GRID <= 600]))):
            print(f"-- {label}: median {np.round(s['median'], 2).tolist()}")
            print(f"   band {np.round(s['lo'], 2).tolist()} to {np.round(s['hi'], 2).tolist()}")
            print(f"   slope {s['slope']:.4f} {np.round(s['slope_ci'], 4).tolist()}, curvature "
                  f"{s['curv']:.2e} {[f'{x:.2e}' for x in s['curv_ci']]}, eps {s['eps']:.4f} "
                  f"{np.round(s['eps_ci'], 4).tolist()}, L {s['L']:.6f} {np.round(s['L_ci'], 6).tolist()}")
    write_table(results)
    draw(results)


if __name__ == "__main__":
    main()
