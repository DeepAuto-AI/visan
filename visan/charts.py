"""The images of the paper's prompts.

visan_chart    the Visan chart (Section 4, Appendix C, Figure 1b): a 1024 x 768 PNG with the
               scenario as the title, the first six historical-context items as the header, the
               lookback as a curve with markers, and a shaded forecast region. On WIT the region
               spans half the lookback and is labeled "not to scale"; on MacroLens it is to scale.
chunk_chart    the Chart of Section 5.6: the scenario title, all context items, a box of summary
               statistics, the history (blue circles), the values of the earlier chunks (red
               squares), and the band of the next chunk. It is redrawn for every chunk.
csv_image      the CSV as Image prompt of Section 5.6, rendered as in the reported runs.
"""
from __future__ import annotations

import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VISAN_PX = (1024, 768)
VISAN_DPI = 128
VISAN_CONTEXT_ITEMS = 6


def _png(fig, dpi: int) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def visan_figure(history, scenario: str, horizon: int, *, context=None, domain=None, ticker=None,
                 to_scale: bool = False):
    """The Visan chart as a matplotlib figure (paper/figure1.py draws it at a higher resolution)."""
    h = np.asarray(history, dtype=float).flatten()
    T = h.size
    fig = plt.figure(figsize=(VISAN_PX[0] / VISAN_DPI, VISAN_PX[1] / VISAN_DPI), dpi=VISAN_DPI)
    fig_h = fig.get_figheight()
    renderer = fig.canvas.get_renderer()

    def bottom_of(artist, gap_in):  # figure fraction just below `artist`, less a gap in inches
        return artist.get_window_extent(renderer).y0 / fig.dpi / fig_h - gap_in / fig_h

    title = fig.text(0.5, 1 - 0.14 / fig_h,
                     textwrap.fill(f"Scenario: {scenario}", width=95, break_on_hyphens=False),
                     ha="center", va="top", fontsize=11, linespacing=1.25)
    top = bottom_of(title, 0.10)
    bullets = []
    for item in (context or [])[:VISAN_CONTEXT_ITEMS]:
        item = item.lstrip("-•* \t").strip()
        if item:
            bullets.append(textwrap.fill(item, width=118, initial_indent="• ",
                                         subsequent_indent="   ", break_on_hyphens=False))
    if bullets:
        block = fig.text(0.045, top, "\n".join(bullets), ha="left", va="top", fontsize=8.5,
                         linespacing=1.3)
        top = bottom_of(block, 0.14)

    left, right, bottom = 0.95 / fig.get_figwidth(), 0.25 / fig.get_figwidth(), 0.78 / fig_h
    ax = fig.add_axes([left, bottom, 1 - left - right, max(top - bottom, 0.2)])
    x = np.arange(-(T - 1), 1)
    span = float(horizon) if to_scale else 0.5 * max(T - 1, 1)
    ax.axvspan(0, span, color="#fdf1dc", zorder=0)
    ax.axvline(0, color="#333333", ls=":", lw=1.1, zorder=1)
    ax.axvline(span, color="#b86f1d", ls="--", lw=1.1, zorder=1)
    ax.plot(x, h, color="#1f77b4", lw=1.3, marker="o", ms=3.2, zorder=3)
    ticks = {int(x[i]): str(int(x[i])) for i in np.round(np.linspace(0, T - 1, 5)).astype(int)}
    ticks[0] = "0\n(now)"
    ticks[span] = f"{int(horizon)}\n(horizon)"
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(ticks.values()))
    margin = 0.03 * (T - 1 + span)
    ax.set_xlim(-(T - 1) - margin, span + margin)
    ax.set_xlabel("time step (relative; right band: forecast region"
                  + (")" if to_scale else ", not to scale)"), fontsize=10)
    ax.set_ylabel(f"{ticker} close price" if ticker else
                  f"{domain} indicator value" if domain else "indicator value", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(True, alpha=0.25, lw=0.6)
    return fig


def visan_chart(sample: dict) -> bytes:
    """The Visan chart of a sample: ticker and scale on MacroLens, domain and no scale on WIT."""
    ticker = sample["metadata"].get("ticker")
    return _png(visan_figure(sample["history"], sample["scenario_text"], int(sample["horizon"]),
                             context=sample["historical_context"], domain=sample["domain"],
                             ticker=ticker, to_scale=ticker is not None), VISAN_DPI)


def _stats(values, label: str) -> str:
    a = np.asarray(values, dtype=float).flatten()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return f"  {label}: (empty)"
    return (f"  {label}: n={a.size}, μ={a.mean():.4f}, σ={a.std():.4f}, "
            f"min={a.min():.4f}, max={a.max():.4f}, last={a[-1]:.4f}")


def chunk_chart(history, scenario: str, k: int, earlier=None, *, context=None, domain=None) -> bytes:
    """The Chart of Section 5.6 for the chunk of the next k steps, after the values `earlier`."""
    h = np.asarray(history, dtype=float)
    T = h.size
    prior = np.asarray(earlier, dtype=float).flatten() if earlier is not None else None
    E = prior.size if prior is not None else 0
    wrap = 130

    title_lines = textwrap.wrap(f"Scenario: {scenario}", width=wrap) if scenario else []
    bullets = []
    for item in context or []:
        item = item.lstrip("- •* \t").strip()
        if item:
            lines = textwrap.fill(item, width=wrap, subsequent_indent="   ").splitlines()
            bullets += [f"• {line}" if i == 0 else line for i, line in enumerate(lines)]
    stats = ["Descriptive stats:", _stats(history, "observed history (pre-anchor)")]
    if E > 0:
        stats.append(_stats(prior, "prior forecast (post-anchor, all)"))
        if E >= 5:
            tail = min(20, E)
            stats.append(_stats(prior[-tail:], f"prior forecast (most recent {tail})"))

    # Heights in inches: a title line, a header line, padding, the plot, and its axis labels.
    title_lh, body_lh, pad, plot_h, axis_h = 0.20, 0.17, 0.40, 4.8, 1.20
    header_h = title_lh * len(title_lines) + body_lh * (len(bullets) + len(stats)) + pad
    fig_h = max(6.0, plot_h + axis_h + header_h)
    dpi = 150
    fig, ax = plt.subplots(figsize=(10.0, fig_h), dpi=dpi)

    end = E + max(2, k)  # the right edge of the band of the next chunk
    ax.plot(list(range(-T + 1, 1)), h, lw=1.5, marker="o", ms=3.0, color="#1f77b4",
            label="observed history")
    if E > 0:
        ax.plot(list(range(1, E + 1)), prior, lw=1.5, marker="s", ms=3.0, ls="--", color="#d62728",
                label="prior forecast")
    ax.axvspan(E, end, color="#fff3d6", alpha=0.6, zorder=0)
    ax.axvline(0, color="#444444", ls=":", lw=1.0, alpha=0.8)
    if E > 0:
        ax.axvline(E, color="#444444", ls="--", lw=1.2, alpha=0.9)
    ax.axvline(end, color="#a05a00", ls="--", lw=1.0, alpha=0.8)

    margin = max(1, int(round(0.05 * (T + E + max(2, k)))))
    ax.set_xlim(-T + 1 - margin, end + margin)
    ticks = sorted({-T + 1, -(T // 2), 0, end} | ({E} if E > 0 else set()))
    labels = []
    for t in ticks:
        if t == 0:
            labels.append("0\n(anchor)")
        elif E > 0 and t == E:
            labels.append(f"+{E}\n(cursor)")
        elif t == end:
            labels.append(f"+{end}\n(horizon, +{k} from cursor)" if E > 0 else f"+{k}\n(horizon)")
        else:
            labels.append(str(t))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel(f"time step (relative; right band: forecast region, k={k})", fontsize=9)
    ax.set_ylabel(f"{domain} value" if domain else "value", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(True, alpha=0.25, lw=0.6)
    if E > 0:
        ax.legend(loc="upper left", fontsize=8)

    if title_lines:
        fig.suptitle("\n".join(title_lines), fontsize=10, y=0.99, va="top")
    y = 0.99 - (title_lh * len(title_lines)) / fig_h - 0.008
    for block in (bullets, stats):
        if block:
            fig.text(0.05, y, "\n".join(block), fontsize=8.5, va="top", ha="left",
                     linespacing=1.25, family="monospace")
            y -= (body_lh * len(block)) / fig_h + 0.008
    fig.tight_layout(rect=(0, 0, 1, 1.0 - header_h / fig_h))
    fig.subplots_adjust(bottom=0.10)
    return _png(fig, dpi)


def csv_image(text: str) -> bytes:
    """The text as a monospace PNG, 1024 px wide, as the reported CSV as Image runs rendered it.
    Lines are not wrapped and the height allows about 14 px a line, so the image cuts lines at
    its right edge and the last lines of a long prompt at its bottom (see the README)."""
    width_px, font_size, dpi = 1024, 9, 100
    lines = text.split("\n")
    h_px = max(200, int(len(lines) * font_size * 1.55) + 40)
    fig = plt.figure(figsize=(width_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("white")
    fig.text(0.01, 1.0, text, family="monospace", fontsize=font_size, va="top")
    return _png(fig, dpi)
