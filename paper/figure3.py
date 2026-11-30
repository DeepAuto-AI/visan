"""Figure 3: the paired contrasts of the three prompts of the Visan evaluation (Section 5.5).

The contrasts, with hierarchical-bootstrap 95 % CIs over (sample, seed) and Holm--Bonferroni
stars over the five MLLMs, come from runs whose per-sample outputs are not part of this
release. Their table, from the submitted version of the paper, is kept below verbatim and
parsed here. Writes results/figures/figure3_contrasts.pdf.

Usage (from the repository root)::
    python -m paper.figure3
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper import style
from visan.config import RESULTS

OUT = RESULTS / "figures" / "figure3_contrasts.pdf"

# Rows of the pairwise-contrast table (dataset, model, contrast, estimate [95 % CI]).
TABLE = r"""
WIT & Llama-4-Scout & Re-injection $-$ text-only & $-0.080$~[$-0.195$, $+0.029$]
 & Llama-4-Scout & \ours{} $-$ text-only & $-0.041$~[$-0.276$, $+0.338$]
 & Llama-4-Scout & \ours{} $-$ re-injection & $+0.039$~[$-0.173$, $+0.393$]
 & Qwen3.5-122B & Re-injection $-$ text-only & $+0.166$~[$+0.079$, $+0.258$]\textsuperscript{**}
 & Qwen3.5-122B & \ours{} $-$ text-only & $-0.257$~[$-0.469$, $-0.060$]\textsuperscript{*}
 & Qwen3.5-122B & \ours{} $-$ re-injection & $-0.423$~[$-0.635$, $-0.204$]\textsuperscript{***}
 & EXAONE-4.5-33B & Re-injection $-$ text-only & $+0.138$~[$+0.026$, $+0.227$]\textsuperscript{*}
 & EXAONE-4.5-33B & \ours{} $-$ text-only & $+0.678$~[$+0.072$, $+1.733$]
 & EXAONE-4.5-33B & \ours{} $-$ re-injection & $+0.540$~[$-0.072$, $+1.635$]
 & GPT-5.1 & Re-injection $-$ text-only & $+0.206$~[$+0.048$, $+0.471$]
 & GPT-5.1 & \ours{} $-$ text-only & $-0.372$~[$-0.543$, $-0.215$]\textsuperscript{***}
 & GPT-5.1 & \ours{} $-$ re-injection & $-0.578$~[$-0.880$, $-0.334$]\textsuperscript{***}
 & Gemini-3-Flash & Re-injection $-$ text-only & $+0.257$~[$+0.196$, $+0.322$]\textsuperscript{***}
 & Gemini-3-Flash & \ours{} $-$ text-only & $-0.505$~[$-0.616$, $-0.410$]\textsuperscript{***}
 & Gemini-3-Flash & \ours{} $-$ re-injection & $-0.763$~[$-0.894$, $-0.627$]\textsuperscript{***}
MacroLens & Llama-4-Scout & Re-injection $-$ text-only & $-0.45$~[$-6.54$, $+5.35$]
 & Llama-4-Scout & \ours{} $-$ text-only & $-15.46$~[$-21.07$, $-10.28$]\textsuperscript{***}
 & Llama-4-Scout & \ours{} $-$ re-injection & $-15.01$~[$-20.91$, $-9.68$]\textsuperscript{***}
 & Qwen3.5-122B & Re-injection $-$ text-only & $+17.41$~[$+11.04$, $+23.19$]\textsuperscript{***}
 & Qwen3.5-122B & \ours{} $-$ text-only & $+10.83$~[$+4.86$, $+17.00$]\textsuperscript{**}
 & Qwen3.5-122B & \ours{} $-$ re-injection & $-6.58$~[$-13.35$, $+0.72$]
 & EXAONE-4.5-33B & Re-injection $-$ text-only & $-8.31$~[$-13.27$, $-3.96$]\textsuperscript{***}
 & EXAONE-4.5-33B & \ours{} $-$ text-only & $+29.30$~[$+22.40$, $+35.93$]\textsuperscript{***}
 & EXAONE-4.5-33B & \ours{} $-$ re-injection & $+37.61$~[$+30.87$, $+43.46$]\textsuperscript{***}
 & GPT-5.1 & Re-injection $-$ text-only & $+22.42$~[$+16.58$, $+27.44$]\textsuperscript{***}
 & GPT-5.1 & \ours{} $-$ text-only & $-7.90$~[$-12.59$, $-2.78$]\textsuperscript{**}
 & GPT-5.1 & \ours{} $-$ re-injection & $-30.32$~[$-35.69$, $-25.02$]\textsuperscript{***}
 & Gemini-3-Flash & Re-injection $-$ text-only & $+18.44$~[$+13.54$, $+23.46$]\textsuperscript{***}
 & Gemini-3-Flash & \ours{} $-$ text-only & $+2.48$~[$-2.65$, $+7.84$]
 & Gemini-3-Flash & \ours{} $-$ re-injection & $-15.96$~[$-21.38$, $-10.24$]\textsuperscript{***}"""

MODELS = ["Llama-4-Scout", "Qwen3.5-122B", "EXAONE-4.5-33B", "GPT-5.1", "Gemini-3-Flash"]  # names in TABLE
SHORT = {"Qwen3.5-122B": "Qwen3.5", "EXAONE-4.5-33B": "EXAONE-4.5"}  # the names the paper uses
SERIES = [  # (contrast label in the table, legend label, color, marker, vertical offset)
    (r"\ours{} $-$ text-only", "Visan $-$ Text-Only", "#1f77b4", "o", 0.24),
    (r"Re-injection $-$ text-only", "Re-Injection $-$ Text-Only", "#ff7f0e", "^", 0.0),
    (r"\ours{} $-$ re-injection", "Visan $-$ Re-Injection", "#2ca02c", "s", -0.24),
]
NUM = r"\$([+-]?\d+(?:\.\d+)?)\$"
ROW = re.compile(
    r"^\s*(WIT|MacroLens)?\s*&\s*([^&]+?)\s*&\s*([^&]+?)\s*&\s*" + NUM
    + r"~\[" + NUM + r", " + NUM + r"\](?:\\textsuperscript\{(\*+)\})?"
)


def read_contrasts() -> dict:
    rows, dataset = {}, None
    for line in TABLE.strip().splitlines():
        m = ROW.match(line)
        if not m:
            continue
        dataset = m.group(1) or dataset
        model, contrast = m.group(2).strip(), m.group(3).strip()
        est, lo, hi = (float(m.group(i)) for i in (4, 5, 6))
        rows[(dataset, model, contrast)] = (est, lo, hi, m.group(7) or "")
    return rows


def main() -> None:
    rows = read_contrasts()
    assert len(rows) == 30, f"expected 30 contrasts, parsed {len(rows)}"
    style.apply(size=7.5)
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    })
    fig_h = 2.62  # inches
    fig, axes = plt.subplots(1, 2, figsize=(5.5, fig_h), sharey=True)
    panels = [("WIT", "MAE Difference"), ("MacroLens", "SMAPE Difference")]
    ys = list(range(len(MODELS)))[::-1]
    star_labels = []  # (axis, text) of the Holm stars
    for ax, (dataset, xlabel) in zip(axes, panels):
        ax.set_axisbelow(True)  # the grid lies under the zero line
        ax.axvline(0.0, color="0.55", lw=0.7, zorder=1)
        span = []
        for contrast, label, color, marker, dy in SERIES:
            for y, model in zip(ys, MODELS):
                est, lo, hi, stars = rows[(dataset, model, contrast)]
                span += [lo, hi]
                ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=1.2, solid_capstyle="butt")
                ax.plot(est, y + dy, marker=marker, color=color, ms=4.2, ls="none",
                        label=label if y == ys[0] else None)
                if stars:
                    star_labels.append((ax, ax.annotate(
                        stars, xy=(hi, y + dy), xytext=(1.5, 0), textcoords="offset points",
                        color=color, va="center", ha="left", fontsize=6.5)))
        lo_all, hi_all = min(span), max(span)
        pad = 0.12 * (hi_all - lo_all)
        ax.set_xlim(lo_all - pad / 2, hi_all + pad)
        ax.set_title(dataset, fontsize=8, pad=3)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="0.9", lw=0.5)
        ax.tick_params(length=2, pad=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([SHORT.get(m, m) for m in MODELS])
    axes[0].set_ylim(-0.55, len(MODELS) - 0.45)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                     bbox_to_anchor=(0.56, 1.0), handletextpad=0.3, columnspacing=1.4)
    fig.canvas.draw()  # the panel titles start 0.04 in below the legend, with no band between them
    leg_h = leg.get_window_extent().height / fig.dpi
    fig.tight_layout(rect=(0, 0, 1, 1 - (leg_h + 0.04) / fig_h), pad=0.3, w_pad=1.2)
    fig.canvas.draw()  # a label that would cross the zero line starts just right of it
    for ax, label in star_labels:
        box, x0 = label.get_window_extent(), ax.transData.transform((0.0, 0.0))[0]
        if box.x0 < x0 < box.x1:
            label.xy = (0.0, label.xy[1])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
