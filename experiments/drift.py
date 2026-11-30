"""Section 5.2: the paired runs of the drift measurement (Table 2, Figure 2; Table 3 uses them).

For each of the 400 WIT samples (visan.data.drift_samples) and seeds 0, 1, and 2, the MLLM
forecasts H = 720 steps twice with the paired-run prompt of Appendix C: once with the scenario
(S) and once with the neutral placeholder (N). Each run is one call.

    python -m experiments.drift llama4_scout      (with vLLM serving the model)
"""
from __future__ import annotations

import argparse
import asyncio

import numpy as np

from visan.config import model_config
from visan.data import SEEDS, drift_samples
from visan.forecaster import Forecaster
from visan.prompts import Prompt, paired_run_prompt
from visan.runs import gather, run_once, run_path, write_log

HORIZON = 720


async def main(model: str, concurrency: int) -> None:
    config = model_config(model)
    forecaster = Forecaster(config)
    samples = drift_samples()

    async def run(sample: dict, seed: int, condition: str):
        text = sample["scenario_text"] if condition == "S" else sample["null_placeholder"]
        prompt = Prompt(paired_run_prompt(sample["history"], text, HORIZON))
        path = run_path("drift", model, sample["sample_id"], seed, condition)
        return await run_once(path, HORIZON, lambda: forecaster.forecast(prompt, HORIZON, seed))

    keys = [(s, seed, c) for s in samples for seed in SEEDS for c in ("S", "N")]
    results = dict(zip([(s["sample_id"], seed, c) for s, seed, c in keys],
                       await gather([run(*k) for k in keys], concurrency)))

    def complete(r) -> bool:  # all 720 values parsed
        return r.values().size >= HORIZON and bool(np.all(np.isfinite(r.values()[:HORIZON])))

    pairs = [(sid, seed) for sid, seed, c in results if c == "S"]
    write_log("drift", model, config, {
        "n_samples": len(samples), "seeds": list(SEEDS), "horizon": HORIZON,
        "n_complete_pairs": sum(complete(results[(sid, seed, "S")]) and complete(results[(sid, seed, "N")])
                                for sid, seed in pairs),
        "strict_parse_rate": {c: float(np.mean([(r.parse_strategy or "").startswith("strict_numeric")
                                                for (_, _, cc), r in results.items() if cc == c]))
                              for c in ("S", "N")},
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="a config in configs/model/")
    ap.add_argument("--concurrency", type=int, default=64)
    args = ap.parse_args()
    asyncio.run(main(args.model, args.concurrency))
