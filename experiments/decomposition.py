"""Section 5.6: the controlled decomposition of the Visan gain (Figure 4).

Six prompts on the 200 WIT samples of the Visan evaluation (visan.data.visan_samples) and seeds
0, 1, and 2, all with the decoding settings of the model config. A prompt with a chunk length
of 20 is redrawn every 20 steps; the others forecast the whole horizon in one call.

    text_only          the paired-run prompt with the historical context and summary statistics
    bare_directive     the same prompt without the context and statistics
    reduced_precision  the text-only prompt with the history rounded to three significant figures
    csv_as_image       the text-only prompt without its last paragraph, as an image
    chart              the chart of visan.charts.chunk_chart
    chart_tail         the chart, with the last 20 history values added to its instruction

The log holds the MAE and SMAPE of each prompt and every paired difference from text_only and
chart, with 95 % CIs from a bootstrap that resamples whole samples (paper/figure4.py reads it).
With --temperature T (the robustness check of Section 5.6), the six prompts run again at
temperature T, and the log also compares them with the temperature-0 text_only and chart runs.
The log names the prompts as the saved runs do (visan.runs.SAVED_NAMES).

    python -m experiments.decomposition llama4_scout     (vLLM serving it, or OPENROUTER_API_KEY)
    python -m experiments.decomposition exaone4_5_33b --temperature 0.3
"""
from __future__ import annotations

import argparse
import asyncio
import zlib

import numpy as np

from visan.config import model_config
from visan.data import SEEDS, visan_samples
from visan.forecaster import Forecaster
from visan.metrics import bootstrap_mean_ci, mae, smape
from visan.prompts import (Prompt, chart_prompt, csv_as_image_prompt, paired_run_prompt,
                           text_only_prompt)
from visan.runs import gather, load_values, run_once, run_path, saved_name, write_log


def round_significant(values, digits: int = 3) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    out = np.array(a, copy=True)
    nz = np.isfinite(a) & (a != 0)
    scale = 10 ** (np.floor(np.log10(np.abs(a[nz]))) - digits + 1)
    out[nz] = np.round(a[nz] / scale) * scale
    return out


# name -> (chunk length, or None for one call; the prompt of a sample for the next k values
# after the values `earlier` of the previous chunks)
PROMPTS = {
    "text_only": (None, lambda s, earlier, k: Prompt(text_only_prompt(s))),
    "chart": (20, lambda s, earlier, k: chart_prompt(s, k, earlier)),
    "bare_directive": (None, lambda s, earlier, k: Prompt(
        paired_run_prompt(s["history"], s["scenario_text"], k))),
    "reduced_precision": (None, lambda s, earlier, k: Prompt(
        text_only_prompt(s, round_significant(s["history"])))),
    "chart_tail": (20, lambda s, earlier, k: chart_prompt(s, k, earlier, tail=True)),
    "csv_as_image": (None, lambda s, earlier, k: csv_as_image_prompt(s)),
}
REFERENCE = ("text_only", "chart")  # the prompts every other prompt is compared with


def _seed(name: str) -> int:
    """A bootstrap seed fixed by the name of the statistic."""
    return zlib.crc32(name.encode()) & 0xFFFF


async def main(model: str, temperature: float | None, concurrency: int) -> None:
    config = model_config(model)
    if temperature is not None:
        config.temperature = temperature
    forecaster = Forecaster(config)
    samples = visan_samples("wit")
    keys = [(s["sample_id"], seed) for s in samples for seed in SEEDS]

    async def run(sample: dict, seed: int, name: str):
        chunk, build = PROMPTS[name]
        horizon = int(sample["horizon"])
        path = run_path("decomposition", model, sample["sample_id"], seed, name, temperature)
        result = await run_once(path, horizon, lambda: forecaster.forecast_in_chunks(
            lambda earlier, k: build(sample, earlier, k), horizon, chunk or horizon, seed))
        return result.values()

    # Columns of forecasts, keyed by the saved name of each prompt; at temperature T, the
    # temperature-0 text-only and chart runs come first, for reference.
    columns: dict[str, dict] = {}
    if temperature is not None:
        for name in REFERENCE:
            columns[saved_name("decomposition", name)] = {
                (sid, seed): load_values(run_path("decomposition", model, sid, seed, name))
                for sid, seed in keys}
    names = list(PROMPTS) if temperature is None else list(PROMPTS)[2:] + list(PROMPTS)[:2]
    for name in names:
        values = await gather([run(s, seed, name) for s in samples for seed in SEEDS], concurrency)
        columns[saved_name("decomposition", name, temperature)] = dict(zip(keys, values))

    errors = {col: {"mae": [], "smape": []} for col in columns}
    n_missing = {col: 0 for col in columns}
    for s in samples:
        for seed in SEEDS:
            for col, by_key in columns.items():
                y = by_key[(s["sample_id"], seed)]
                if y is None:
                    n_missing[col] += 1
                    continue
                errors[col]["mae"].append((s["sample_id"], seed, mae(y, s["gt_future"])))
                errors[col]["smape"].append((s["sample_id"], seed, smape(y, s["gt_future"])))

    def difference(a: str, b: str, metric: str) -> dict:
        ea = {(sid, seed): v for sid, seed, v in errors[a][metric]}
        eb = {(sid, seed): v for sid, seed, v in errors[b][metric]}
        records = [(*k, ea[k] - eb[k]) for k in sorted(set(ea) & set(eb))
                   if np.isfinite(ea[k]) and np.isfinite(eb[k])]
        return bootstrap_mean_ci(records, seed=_seed(f"{a}_{b}_{metric}"))

    anchors = [saved_name("decomposition", n, t) for t in (None, temperature) for n in REFERENCE
               if saved_name("decomposition", n, t) in columns]
    write_log("decomposition", model, config, {
        "dataset": "wit", "n_samples": len(samples), "seeds": list(SEEDS),
        "arms": list(columns), "n_missing_per_arm": n_missing,
        "per_arm_metrics_ci": {col: {m: bootstrap_mean_ci([r for r in errors[col][m] if np.isfinite(r[2])],
                                                           seed=_seed(f"{col}_{m}"))
                                     for m in ("mae", "smape")} for col in columns},
        "paired_diffs": {f"{col}_minus_{anchor}_{m}": difference(col, anchor, m)
                         for col in columns for anchor in dict.fromkeys(anchors) if col != anchor
                         for m in ("mae", "smape")},
    }, name=model if temperature is None else f"{model}_t{temperature}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="a config in configs/model/")
    ap.add_argument("--temperature", type=float, default=None,
                    help="decoding temperature of the robustness check; the configs decode greedily")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    asyncio.run(main(args.model, args.temperature, args.concurrency))
