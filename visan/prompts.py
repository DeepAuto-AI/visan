"""The prompts of the paper.

paired_run_prompt   the paired-run prompt of Appendix C (Sections 5.2 and 5.3); the null
                    condition passes the neutral placeholder as the scenario
chunk_prompt        one chunk of a re-injected run (Appendix C, Section 5.4): the scenario is
                    restated and the values of the earlier chunks follow the history
text_only_prompt    the text-only prompt of Section 5.6: the paired-run prompt with the
                    historical context and the summary statistics of the history
chart_prompt        the Chart of Section 5.6 for one chunk, optionally with the last 20 history
                    values in its instruction (Chart + Tail)
csv_as_image_prompt the CSV as Image prompt of Section 5.6
visan_prompt        the Visan prompt of Section 4 and Appendix C: the chart, then the directive
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .charts import chunk_chart, csv_image, visan_chart

INSTRUCTION = ("You are a forecasting assistant. Given the historical time series and the "
               "forward-looking scenario below, forecast the next {horizon} values.")
DIRECTIVE = "Produce exactly {horizon} numerical values, one per line, numerical only. No commentary."
HISTORY_HEADER = "Observed history (pre-anchor, most recent last):"
EARLIER_HEADER = ("Prior forecast (post-anchor, already predicted in earlier chunks; "
                  "first row = first post-anchor step):")
CHART_INSTRUCTION = ("You are a forecasting assistant. The attached chart image shows the "
                     "historical time series and the forward-looking scenario. Use the chart "
                     "to forecast the next {horizon} values.")
TAIL_HEADER = "Most recent observed values (pre-anchor, digit-precise, most recent last):"
VISAN_DIRECTIVE = ("Use the attached chart as the sole input. Forecast {horizon} consecutive future "
                   "values starting at step 1, one numeric value per line, no commentary.")


@dataclass(frozen=True)
class Prompt:
    """One user message: the text, after an image when there is one."""
    text: str
    image: bytes | None = None


def _csv(values) -> str:
    return "\n".join(["step;value"] + [f"{i + 1};{v:.4f}" for i, v in enumerate(values)])


def _stats(values, label: str) -> str:
    a = np.asarray(values, dtype=float).flatten()
    a = a[~np.isnan(a)]
    if a.size == 0:
        return f"  {label}: (empty)"
    return (f"  {label}: n={a.size}, mean={a.mean():.4f}, std={a.std():.4f}, "
            f"min={a.min():.4f}, max={a.max():.4f}, last={a[-1]:.4f}")


def chunk_prompt(history, scenario: str, k: int, earlier=None, *, context=None,
                 with_stats: bool = False) -> str:
    """The prompt for the next k values: instruction, scenario, [context], [statistics], history,
    [the values of the earlier chunks], directive. Without earlier values, context, or
    statistics, it is the paired-run prompt of Appendix C."""
    h = np.asarray(history, dtype=float).flatten()
    prior = np.asarray(earlier, dtype=float).flatten() if earlier is not None else np.empty(0)
    blocks = [INSTRUCTION.format(horizon=k), f"Scenario: {scenario or 'No additional information.'}"]
    if context:
        blocks.append("Context:\n" + "\n".join(f"- {item}" for item in context))
    if with_stats:
        stats = ["Descriptive stats:", _stats(h, "observed history (pre-anchor)")]
        if prior.size > 0:
            stats.append(_stats(prior, "prior forecast (post-anchor, all)"))
            if prior.size >= 5:
                tail = min(20, prior.size)
                stats.append(_stats(prior[-tail:], f"prior forecast (most recent {tail})"))
        blocks.append("\n".join(stats))
    history_block = f"{HISTORY_HEADER}\n{_csv(h)}"
    if prior.size > 0:
        history_block += f"\n\n{EARLIER_HEADER}\n{_csv(prior)}"
    blocks += [history_block, DIRECTIVE.format(horizon=k)]
    return "\n\n".join(blocks)


def paired_run_prompt(history, scenario: str, horizon: int) -> str:
    """The paired-run prompt of Appendix C for the whole horizon."""
    return chunk_prompt(history, scenario, horizon)


def text_only_prompt(sample: dict, history=None) -> str:
    """The text-only prompt of Section 5.6 for the whole horizon. Reduced Precision passes the
    rounded history."""
    return chunk_prompt(sample["history"] if history is None else history, sample["scenario_text"],
                        int(sample["horizon"]), context=sample["historical_context"],
                        with_stats=True)


def chart_instruction(k: int) -> str:
    return CHART_INSTRUCTION.format(horizon=k) + "\n\n" + DIRECTIVE.format(horizon=k)


def chart_prompt(sample: dict, k: int, earlier=None, *, tail: bool = False) -> Prompt:
    """The Chart of Section 5.6 for the next k values; with tail, Chart + Tail."""
    text = chart_instruction(k)
    if tail:
        text += f"\n\n{TAIL_HEADER}\n" + "\n".join(f"{v:.4f}" for v in sample["history"][-20:])
    image = chunk_chart(sample["history"], sample["scenario_text"], k, earlier,
                        context=sample["historical_context"], domain=sample["domain"])
    return Prompt(text, image)


def csv_as_image_prompt(sample: dict) -> Prompt:
    """CSV as Image (Section 5.6): the text-only prompt without its last paragraph, as an image."""
    body = text_only_prompt(sample).rsplit("\n\n", 1)[0]
    return Prompt(chart_instruction(int(sample["horizon"])), csv_image(body))


def visan_prompt(sample: dict) -> Prompt:
    """The Visan prompt of a sample (Section 4, Appendix C)."""
    return Prompt(VISAN_DIRECTIVE.format(horizon=int(sample["horizon"])), visan_chart(sample))
