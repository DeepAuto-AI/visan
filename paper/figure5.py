"""Figure 5 (Appendix E): absolute forecast error by model and prompt in the Visan evaluation.

The per-sample outputs behind these errors are not part of this release, and the figure of them
in the submitted version of the paper (paper/submitted_figure3.pdf, written by matplotlib) is the
only record of their values. This script reads them back from that PDF's vector geometry: each
bar is a filled rectangle, each 95 % CI a vertical line, and the y-axis tick labels fix the
linear map from page coordinates to data values. It prints every recovered value and redraws the
figure as horizontal bars, with the models in the order of Figure 3 and the prompt names of the
paper, to results/figures/figure5_absolute.pdf.

Usage (from the repository root)::
    python -m paper.figure5
"""
from __future__ import annotations

import re
import zlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper import style
from visan.config import RESULTS, ROOT

SRC = ROOT / "paper" / "submitted_figure3.pdf"
OUT = RESULTS / "figures" / "figure5_absolute.pdf"

PANELS = ["WIT", "MacroLens"]  # left to right in the submitted figure
TICK_NAMES = {"Scout": "Llama-4-Scout", "Qwen3.5": "Qwen3.5", "EXAONE": "EXAONE-4.5",
              "GPT-5.1": "GPT-5.1", "Gemini": "Gemini-3-Flash"}
# Bar fill in the submitted figure -> prompt (grey: text-only, hatched orange: text
# re-injection, blue: Visan).
FILLS = {"0.8274509804 g": "Text-only", "1 0.4980392157 0.0549019608 rg": "Re-injection",
         "0.1215686275 0.4666666667 0.7058823529 rg": "Visan"}
CONDITIONS = ["Text-only", "Re-injection", "Visan"]
STYLE = {  # condition -> (face color, hatch, legend label)
    "Text-only": ("0.78", "", "Text-Only"),
    "Re-injection": ("#ff7f0e", "////", "Re-Injection ($k=20$)"),
    "Visan": ("#1f77b4", "", "Visan"),
}
FLOAT = r"(-?\d+(?:\.\d+)?)"


def content_stream(pdf: bytes) -> str:
    """The page content stream: the FlateDecode stream that draws text."""
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        try:
            text = zlib.decompress(m.group(1)).decode("latin-1")
        except zlib.error:
            continue
        if " TJ" in text:
            return text
    raise ValueError(f"no text-drawing content stream in {SRC}")


def read_figure() -> dict:
    s = content_stream(SRC.read_bytes())
    # Each data artist is drawn inside its axes clip: "q x y w h re W n ... Q".
    clip_re = re.compile(r"q " + r" ".join([FLOAT] * 4) + r" re W n (.*?)\nQ", re.S)
    clips, bars, whiskers = [], [], []
    for m in clip_re.finditer(s):
        x0, y0, w, h = (float(m.group(i)) for i in range(1, 5))
        if (x0, y0, w, h) not in clips:
            clips.append((x0, y0, w, h))
        body = m.group(5)
        head = " ".join(body.split("\n\n")[0].split())
        rect = re.search(r"\n" + FLOAT + " " + FLOAT + r" m\n" + FLOAT + " " + FLOAT + r" l\n"
                         + FLOAT + " " + FLOAT + r" l\n" + FLOAT + " " + FLOAT + r" l\nh\n\nB", body)
        fill = next((c for f, c in FILLS.items() if f in head), None)
        if rect and fill:
            xs = [float(rect.group(i)) for i in (1, 3, 5, 7)]
            ys = [float(rect.group(i)) for i in (2, 4, 6, 8)]
            bars.append({"x": (min(xs) + max(xs)) / 2, "y0": min(ys), "y1": max(ys),
                         "cond": fill, "clip": (x0, y0, w, h)})
        if " 1.5 w" in head:  # error-bar stems: vertical segments, 1.5 pt wide
            for seg in re.finditer(FLOAT + " " + FLOAT + r" m\n" + FLOAT + " " + FLOAT + r" l\n\nS", body):
                xa, ya, xb, yb = (float(seg.group(i)) for i in range(1, 5))
                if abs(xa - xb) < 1e-6:
                    whiskers.append({"x": xa, "lo": min(ya, yb), "hi": max(ya, yb), "clip": (x0, y0, w, h)})
    assert len(clips) == 2, f"expected two axes, found {len(clips)}"
    clips.sort()

    # Gridlines (alpha state /A3) sit at the y ticks; the tick label follows each one.
    tick_re = re.compile(r"/A3 gs .*?\n" + FLOAT + " " + FLOAT + r" m\n" + FLOAT + " " + FLOAT
                         + r" l\n\nS\nQ.*?\[ \(([-\d.]+)\) \] TJ", re.S)
    ticks = {c: [] for c in clips}
    for m in tick_re.finditer(s):
        xa, ya, xb, yb = (float(m.group(i)) for i in range(1, 5))
        if abs(ya - yb) > 1e-6:
            continue
        clip = next(c for c in clips if abs(c[0] - xa) < 1e-3)
        ticks[clip].append((ya, float(m.group(5))))

    # Rotated x tick labels name the models, left to right.
    label_re = re.compile(r"0\.9396926208 0\.3420201433 -0\.3420201433 0\.9396926208 " + FLOAT
                          + r"\s+" + FLOAT + r" cm\nBT\n/F1 9 Tf\n0 0 Td\n\[(.*?)\] TJ", re.S)
    labels = [(float(m.group(1)), "".join(re.findall(r"\((.*?)\)", m.group(3))))
              for m in label_re.finditer(s)]

    out = {}
    for panel, clip in zip(PANELS, clips):
        pairs = ticks[clip]
        assert len(pairs) >= 2, f"{panel}: fewer than two y ticks"
        slope, icpt = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
        def value(y: float) -> float:
            return slope * y + icpt

        pbars = sorted((b for b in bars if b["clip"] == clip), key=lambda b: b["x"])
        pwhisk = [w for w in whiskers if w["clip"] == clip]
        names = [TICK_NAMES[n] for x, n in
                 sorted(lab for lab in labels if clip[0] - 40 < lab[0] < clip[0] + clip[2])]
        assert len(pbars) == 15 and len(pwhisk) == 15 and len(names) == 5, \
            (panel, len(pbars), len(pwhisk), names)
        for cond in CONDITIONS:
            cbars = [b for b in pbars if b["cond"] == cond]
            for name, b in zip(names, cbars):
                w = min(pwhisk, key=lambda w: abs(w["x"] - b["x"]))
                assert abs(w["x"] - b["x"]) < 1e-3, (panel, name, cond)
                out[(panel, name, cond)] = (value(b["y1"]), value(w["lo"]), value(w["hi"]))
        out[(panel, "_models")] = names
    return out


def main() -> None:
    vals = read_figure()
    for panel in PANELS:
        print(f"\n{panel}  (mean [95% CI])")
        for name in vals[(panel, "_models")]:
            cells = "  ".join(f"{c}: {m:7.3f} [{lo:7.3f}, {hi:7.3f}]"
                              for c in CONDITIONS for m, lo, hi in [vals[(panel, name, c)]])
            print(f"  {name:15s} {cells}")

    style.apply(size=7.5)
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "hatch.linewidth": 0.5,
    })
    order = ["Llama-4-Scout", "Qwen3.5", "EXAONE-4.5", "GPT-5.1", "Gemini-3-Flash"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), sharey=True)
    ys = np.arange(len(order))[::-1].astype(float)
    height = 0.26
    for ax, panel, xlabel in zip(axes, PANELS, ["MAE", "SMAPE (%)"]):
        assert sorted(vals[(panel, "_models")]) == sorted(order), vals[(panel, "_models")]
        for j, cond in enumerate(CONDITIONS):  # text-only on top within each model
            color, hatch, label = STYLE[cond]
            m, lo, hi = (np.array([vals[(panel, n, cond)][i] for n in order]) for i in range(3))
            y = ys + (1 - j) * height
            ax.barh(y, m, height, color=color, hatch=hatch, edgecolor="white", linewidth=0.4,
                    label=label, zorder=2)
            ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor="0.15", elinewidth=0.7,
                        capsize=1.6, capthick=0.7, zorder=3)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5 if panel == "WIT" else 20))
        ax.set_title(panel, fontsize=8, pad=3)
        ax.grid(axis="x", color="0.9", lw=0.5, zorder=0)
        ax.tick_params(length=2, pad=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(order)
    axes[0].set_ylim(-0.55, len(order) - 0.45)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.56, 1.04), handlelength=1.4, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
