"""Figure 4: decomposition of the Visan gain on WIT (Section 5.6).

Reads the logs of experiments/decomposition.py (no inference):
  outputs/decomposition/logs/<model>.json               the six prompts at temperature 0
  outputs/decomposition/logs/exaone4_5_33b_t0.3.json    the robustness check at temperature 0.3
and draws, for each model and variant, the MAE difference from the text-only prompt with its
95 % CI as recorded in the log. Values beyond the axis are printed next to their arrows. Prints
the temperature-0.3 contrast of Section 5.6. Writes results/figures/figure4_decomposition.pdf.

Usage (from the repository root)::
    python -m paper.figure4
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper import style
from visan.config import OUTPUTS, RESULTS
from visan.runs import saved_name

LOGS = OUTPUTS / "decomposition" / "logs"
FIG = RESULTS / "figures" / "figure4_decomposition.pdf"

MODELS = [("llama4_scout", "Llama-4-Scout"), ("qwen3_5_122b_a10b", "Qwen3.5"),
          ("exaone4_5_33b", "EXAONE-4.5"), ("gpt5_1", "GPT-5.1"),
          ("gemini3_flash_preview", "Gemini-3-Flash")]
VARIANTS = [  # (prompt, label, color, marker)
    ("bare_directive", "Bare Directive", "0.45", "o"),
    ("reduced_precision", "Reduced Precision", "0.45", "s"),
    ("csv_as_image", "CSV as Image", "#9467bd", "D"),
    ("chart", "Chart", "#1f77b4", "o"),
    ("chart_tail", "Chart + Tail", "#0b3d91", "D"),
]
XLIM = (-0.95, 1.35)


def contrasts() -> dict:
    """{(model, variant): (mean, lo, hi)} of the variant minus the text-only prompt (MAE)."""
    out = {}
    text_only = saved_name("decomposition", "text_only")  # the logs use the names of the saved runs
    for key, _ in MODELS:
        d = json.loads((LOGS / f"{key}.json").read_text())
        assert d["n_samples"] == 200 and d["seeds"] == [0, 1, 2], key
        assert not any(d["n_missing_per_arm"].values()), (key, d["n_missing_per_arm"])
        for v, *_ in VARIANTS:
            c = d["paired_diffs"][f"{saved_name('decomposition', v)}_minus_{text_only}_mae"]
            out[(key, v)] = (c["mean"], c["ci_low"], c["ci_high"])
    return out


def figure(c: dict) -> None:
    style.apply(size=7)
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.3, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "xtick.major.size": 2, "ytick.major.size": 0,
    })
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(5.5, 1.9), sharey=True)
    ys = list(range(len(MODELS)))[::-1]
    for ax, (v, label, color, marker) in zip(axes, VARIANTS):
        ax.set_axisbelow(True)
        ax.axvline(0, color="0.55", lw=0.7, zorder=1)
        for y, (key, _) in zip(ys, MODELS):
            m, lo, hi = c[(key, v)]
            if m > XLIM[1]:  # off the shared scale: an arrow at the edge with the value
                ax.annotate("", xy=(XLIM[1], y), xytext=(XLIM[1] - 0.55, y),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                            mutation_scale=7))
                ax.text(XLIM[1], y + 0.2, f"{m:+,.0f}" if m >= 100 else f"{m:+.1f}",
                        color=color, fontsize=6, ha="right", va="bottom")  # above the arrow, clear of x = 0
                continue
            ax.plot([lo, hi], [y, y], color=color, lw=1.4, solid_capstyle="butt")
            ax.plot(m, y, marker=marker, color=color, ms=4.0, ls="none")
        ax.set_xlim(*XLIM)
        ax.set_xticks([-0.5, 0, 0.5, 1.0])
        ax.set_xticklabels(["$-0.5$", "0", "0.5", "1"])
        ax.set_title(label, fontsize=7, pad=3, color=color if color != "0.45" else "0.25")
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.tick_params(length=2, pad=1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab in MODELS])
    axes[0].set_ylim(-0.6, len(MODELS) - 0.4)
    fig.supxlabel("MAE Difference From the Text-Only Prompt (Negative Is Better)", fontsize=7, y=0.0)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight", pad_inches=0.02)


def main() -> None:
    c = contrasts()
    for v, label, *_ in VARIANTS:
        print(f"{label}: " + ", ".join(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                                       for m, lo, hi in (c[(key, v)] for key, _ in MODELS)))
    figure(c)
    t = json.loads((LOGS / "exaone4_5_33b_t0.3.json").read_text())
    chart, text_only = (saved_name("decomposition", v, 0.3) for v in ("chart", "text_only"))
    x = t["paired_diffs"][f"{chart}_minus_{text_only}_mae"]
    print(f"temperature 0.3, EXAONE chart minus text-only: {x['mean']:+.3f} "
          f"[{x['ci_low']:+.3f}, {x['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
