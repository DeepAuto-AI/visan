"""Figure 1: the two prompts for one WIT sample, and the drift envelope.

(a) The text-only prompt (visan.prompts.paired_run_prompt) for WIT sample
    Economy_long_term_0146, with the scenario and the history rows shortened for display.
(b) The Visan prompt for the same sample: the chart of visan.charts.visan_figure, drawn at three
    times its prompt resolution with its blank margin trimmed, followed by the directive
    visan.prompts.VISAN_DIRECTIVE.
(c) The envelope U_h of Theorem 1 in its three regimes, a schematic with illustrative
    constants (asymptote a = 80.064, timescale tau = 357 steps). The linear and exponential curves
    share its epsilon_max, and a cross marks h = tau on the bounded curve.

The chart is drawn before the figure style is applied, so it is the image the models read. All
positions are in inches, so the two cards and the plot box of (c) share their top and bottom
edges, and the PDF is exactly the text width of the paper.
Writes results/figures/figure1_overview.pdf.

Usage (from the repository root)::
    python -m paper.figure1
"""
from __future__ import annotations

import io
import textwrap

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from paper import style
from paper.style import GRAY, GRAY_LIGHT, INK, INK2, MONO
from visan.charts import VISAN_DPI, visan_figure
from visan.config import RESULTS
from visan.data import load_samples
from visan.prompts import VISAN_DIRECTIVE, paired_run_prompt

OUT = RESULTS / "figures" / "figure1_overview.pdf"
SAMPLE_ID = "Economy_long_term_0146"
A_SCHEMATIC, TAU_SCHEMATIC = 80.064, 357.0  # illustrative constants of the schematic
SERIES = "#1f77b4"   # line color of the chart; the history rows of (a) use it too
RED = "#d62728"
CARD_FACE = "#f6f6f4"

W, FIG_H = 5.5, 2.50                      # the text width of the paper, and the figure height
X0, RM, ABOVE, BELOW = 0.01, 0.05, 0.19, 0.27  # left inset, right margin, room for titles and x label
GAP_AB, GAP_BC, WC = 0.10, 0.30, 1.22     # the text card (a) takes the width that remains
PAD, GAP_IMG = 0.06, 0.05                 # card padding and the gap between chart and directive
FS, LS = 5.6, 1.22                        # prompt font size (pt) and line spacing
LH = FS * LS / 72                         # prompt line height (in)


def load_sample() -> dict:
    return next(s for s in load_samples("wit") if s["sample_id"] == SAMPLE_ID)


def chart_image(s: dict) -> np.ndarray:
    """The Visan chart at three times its prompt resolution, with the blank margin trimmed."""
    fig = visan_figure(s["history"], s["scenario_text"], int(s["horizon"]),
                       context=s["historical_context"], domain=s["domain"])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=3 * VISAN_DPI)
    plt.close(fig)
    img = np.asarray(Image.open(buf).convert("RGB"))
    rows, cols = np.where(img.min(axis=2) < 245)
    m = 3 * 6  # six prompt pixels of margin
    return img[max(rows.min() - m, 0):rows.max() + m, max(cols.min() - m, 0):cols.max() + m]


def wrap(text: str, width_in: float) -> list[str]:
    """Wrap `text` to the number of monospace characters that fit in `width_in` inches."""
    return textwrap.wrap(text, width=int(width_in * 72 / (0.6 * FS)), break_on_hyphens=False)


def text_prompt_lines(s: dict, width_in: float) -> list[tuple[str, str]]:
    """(line, color) pairs of the text-only prompt; the scenario keeps two lines, the history two rows."""
    blocks = paired_run_prompt(s["history"], s["scenario_text"], int(s["horizon"])).split("\n\n")
    assert len(blocks) == 4, blocks
    instruction, scenario, history, directive = blocks
    scen = wrap(scenario, width_in - 4 * 0.6 * FS / 72)[:2]  # room for the " ..." that ends it
    scen[-1] = scen[-1].rstrip(",.;") + " ..."
    header, csv_head, *rows = history.split("\n")
    lines = [(t, INK) for t in wrap(instruction, width_in)] + [("", INK)]
    lines += [(t, INK) for t in scen] + [("", INK)]
    lines += [(t, INK) for t in wrap(header, width_in)]
    lines += [(csv_head, INK2), (rows[0], SERIES), ("...", INK2), (rows[-1], SERIES), ("", INK)]
    return lines + [(t, INK) for t in wrap(directive, width_in)]


def card(fig, x: float, y: float, w: float, h: float) -> None:
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                  transform=fig.dpi_scale_trans, facecolor=CARD_FACE,
                                  edgecolor=GRAY_LIGHT, linewidth=0.7, zorder=0))


def mono_lines(fig, x: float, top: float, lines: list[tuple[str, str]]) -> None:
    for i, (t, color) in enumerate(lines):
        fig.text(x, top - i * LH, t, transform=fig.dpi_scale_trans, family=MONO, fontsize=FS,
                 color=color, va="top", ha="left")


def title(fig, x: float, y: float, text: str) -> None:
    fig.text(x, y, text, transform=fig.dpi_scale_trans, fontsize=7.5, fontweight="bold",
             va="bottom", ha="left")


def panel_envelope(ax) -> None:
    h = np.linspace(0, 720, 400)
    L = np.exp(-1 / TAU_SCHEMATIC)
    eps = A_SCHEMATIC * (1 - L)
    L_exp = 1.0015  # any L > 1; this one keeps the curve on the panel past mid-horizon
    top = 175
    ax.plot(h, np.minimum(eps * (L_exp ** h - 1) / (L_exp - 1), top + 10), color=RED,
            ls=(0, (1, 1.2)), lw=1.4)
    ax.plot(h, eps * h, color=GRAY, ls=(0, (4, 2)), lw=1.1)
    ax.plot(h, eps * (1 - L ** h) / (1 - L), color=INK, lw=1.4)
    labels = [  # (text, color, x, y), right-aligned two-line labels beside each curve
        ("$L>1$\nExponential", RED, 452, 159), ("$L=1$\nLinear", GRAY, 712, 106),
        ("$L<1$\nBounded", INK, 712, 41)]
    for text, color, x, y in labels:
        ax.text(x, y, text, color=color, fontsize=6, ha="right", va="center", linespacing=1.15)
    ax.axhline(A_SCHEMATIC, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
    # The lunate epsilon is the glyph of LaTeX's \epsilon in the paper; mathtext's \epsilon is the curly one.
    ax.text(10, A_SCHEMATIC + 2.5, r"$ϵ_{\max}/(1-L)$", fontsize=6, color=INK2, ha="left",
            va="bottom")  # left of every curve's crossing of the asymptote
    u_tau = A_SCHEMATIC * (1 - np.exp(-1))
    ax.plot([TAU_SCHEMATIC, TAU_SCHEMATIC], [0, u_tau], color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.plot(TAU_SCHEMATIC, u_tau, marker="x", ms=4.5, mew=1.2, color=INK, ls="none")
    ax.set_xlim(0, 720)
    ax.set_ylim(0, top)
    ax.set_xticks([TAU_SCHEMATIC], [r"$\tau$"])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Horizon $h$", labelpad=1.5)
    ax.set_ylabel(r"Envelope $U_h \geq |\Delta_h|$", labelpad=3)


def main() -> None:
    s = load_sample()
    img = chart_image(s)  # before the figure style, so the chart is the image the models read
    style.apply(size=7)

    # The common card and plot height follows from FIG_H; the chart fills card (b) above the
    # directive, and the directive wraps to the width of the chart.
    H = FIG_H
    hc = H - ABOVE - BELOW
    directive_text, n_dir = VISAN_DIRECTIVE.format(horizon=int(s["horizon"])), 3
    for _ in range(5):
        img_h = hc - 2 * PAD - GAP_IMG - n_dir * LH
        img_w = img_h * img.shape[1] / img.shape[0]
        directive = [(t, INK) for t in wrap(directive_text, img_w)]
        if len(directive) == n_dir:
            break
        n_dir = len(directive)
    assert len(directive) == n_dir
    wb = img_w + 2 * PAD
    WA = W - X0 - RM - WC - GAP_BC - wb - GAP_AB
    fig = plt.figure(figsize=(W, H))

    xa, xb, xc = X0, X0 + WA + GAP_AB, W - RM - WC
    lines = text_prompt_lines(s, WA - 2 * PAD)
    assert len(lines) * LH + 2 * PAD <= hc, (len(lines), hc)
    card(fig, xa, BELOW, WA, hc)
    mono_lines(fig, xa + PAD, BELOW + hc - PAD, lines)

    card(fig, xb, BELOW, wb, hc)
    ax_img = fig.add_axes([(xb + PAD) / W, (BELOW + hc - PAD - img_h) / H, img_w / W, img_h / H])
    ax_img.imshow(img, interpolation="lanczos", aspect="auto")
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for side in ax_img.spines.values():
        side.set_color(GRAY_LIGHT)
        side.set_linewidth(0.6)
    mono_lines(fig, xb + PAD, BELOW + PAD + len(directive) * LH, directive)

    ax_env = fig.add_axes([xc / W, BELOW / H, WC / W, hc / H])
    panel_envelope(ax_env)

    for x, text in ((xa, "(a) Text-Only Prompt"), (xb, "(b) Visan Prompt"), (xc, "(c) Drift Envelope")):
        title(fig, x, BELOW + hc + 0.04, text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600)


if __name__ == "__main__":
    main()
