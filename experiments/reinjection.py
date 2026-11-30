"""Section 5.4: paired runs that restate the scenario every 20 steps (Table 5).

For each of the 400 WIT samples and seeds 0, 1, and 2, the MLLM forecasts H = 720 steps in 36
chunks of k = 20. Each chunk prompt restates the scenario (S) or the neutral placeholder (N), and
lists the values of the earlier chunks after the history (Appendix C). With --random-text, each
restated text is replaced by random text from a fixed list of common English words,
length-matched in characters.

    python -m experiments.reinjection llama4_scout                  (with vLLM serving the model)
    python -m experiments.reinjection llama4_scout --random-text
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import random

import numpy as np

from visan.config import model_config
from visan.data import SEEDS, drift_samples
from visan.forecaster import Forecaster
from visan.prompts import Prompt, chunk_prompt
from visan.runs import gather, run_once, run_path, write_log

HORIZON = 720
K = 20
WORDS = (
    "the and that with from this they have been which were when about "
    "would there could other their what some after also more before "
    "into through between under during while though many those though "
    "first second further therefore however moreover hence "
    "morning evening Tuesday Wednesday Thursday Friday Saturday Sunday "
    "report reading observed paper letter article column "
    "table figure section reference appendix outline draft margin "
    "plain smooth rough simple complex modest unique standard usual "
    "open close return offer answer reply request return present "
    "fellow guest visitor neighbour stranger participant "
    "blue green silver crimson yellow violet orange amber "
    "common ordinary regular typical unusual usual "
).split()


def random_words(n_chars: int, seed: int) -> str:
    """Words drawn from WORDS with `seed`, joined by spaces, up to about n_chars characters."""
    rng = random.Random(int(seed))
    words: list[str] = []
    length = 0
    target = max(0, int(n_chars))
    while length < target:
        w = rng.choice(WORDS)
        if length + len(w) + 1 > target + 5:
            break
        words.append(w)
        length += len(w) + 1
    text = " ".join(words)
    if len(text) > target + 5:
        text = text[:target].rsplit(" ", 1)[0]
    return text


def restated_texts(sample: dict, seed: int, random_text: bool) -> dict[str, str]:
    """The texts restated in the S and N runs of a (sample, seed)."""
    if not random_text:
        return {"S": sample["scenario_text"], "N": sample["null_placeholder"]}
    key = int(hashlib.sha256(f"{sample['sample_id']}|{seed}".encode()).hexdigest()[:8], 16)
    return {"S": random_words(len(sample["scenario_text"]), key * 17 + 1),
            "N": random_words(len(sample["null_placeholder"]), key * 17 + 2)}


async def main(model: str, random_text: bool, concurrency: int) -> None:
    experiment = "random_text" if random_text else "reinjection"
    config = model_config(model)
    forecaster = Forecaster(config)
    samples = drift_samples()

    async def run(sample: dict, seed: int, condition: str):
        text = restated_texts(sample, seed, random_text)[condition]

        def make_prompt(earlier, k):
            return Prompt(chunk_prompt(sample["history"], text, k, earlier))

        path = run_path(experiment, model, sample["sample_id"], seed, condition)
        return await run_once(path, HORIZON,
                              lambda: forecaster.forecast_in_chunks(make_prompt, HORIZON, K, seed))

    keys = [(s, seed, c) for s in samples for seed in SEEDS for c in ("S", "N")]
    results = await gather([run(*k) for k in keys], concurrency)
    write_log(experiment, model, config, {
        "n_samples": len(samples), "seeds": list(SEEDS), "horizon": HORIZON, "k": K,
        "n_failed": sum((r.parse_strategy or "").startswith("failed") for r in results),
        "n_complete": sum(bool(np.all(np.isfinite(r.values()))) for r in results),
    }, name=model if not random_text else f"{model}_random_text")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="a config in configs/model/")
    ap.add_argument("--random-text", action="store_true",
                    help="restate random text from the word list instead of the scenario")
    ap.add_argument("--concurrency", type=int, default=64)
    args = ap.parse_args()
    asyncio.run(main(args.model, args.random_text, args.concurrency))
