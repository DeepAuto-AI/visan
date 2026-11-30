"""The saved runs: where each one lives, the name of its prompt in the file, and the run logs.

outputs/<experiment>/runs/<model>/<sample>_seed<seed>_<name>.json   one run (a ForecastResult)
outputs/attention/captures/<model>/<sample>_seed0_scenario.json      one attention capture
outputs/<experiment>/logs/<model>.json                               the log of a driver

The random-text and temperature runs sit beside the others (see run_path) and have logs of their
own. The code uses the names of the paper; SAVED_NAMES gives the name of each prompt in the run
files.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path

import numpy as np

from .config import OUTPUTS
from .forecaster import ForecastResult

SAVED_NAMES = {
    # Section 5.2: the paired runs with the scenario (S) and with the neutral placeholder (N).
    "drift": {"S": "text_S", "N": "text_N"},
    # Section 5.4: re-injection of the scenario or placeholder, and of random text in their place.
    "reinjection": {"S": "text_reinj_S", "N": "text_reinj_N"},
    "random_text": {"S": "text_rand_S", "N": "text_rand_N"},
    # Section 5.6: the six prompts of the decomposition.
    "decomposition": {"text_only": "no_fix", "bare_directive": "text_bare",
                      "reduced_precision": "text_lowprec", "csv_as_image": "csv_image",
                      "chart": "visan_k20", "chart_tail": "chart_tail20"},
}
# The names of the text-only and chart runs of the robustness check of Section 5.6.
SAVED_NAMES_ABOVE_ZERO = {"text_only": "no_fix_regen", "chart": "visan_regen"}
FOLDERS = {"drift": "drift", "reinjection": "reinjection", "random_text": "reinjection",
           "decomposition": "decomposition", "attention": "attention"}


def saved_name(experiment: str, name: str, temperature: float | None = None) -> str:
    if temperature is not None and name in SAVED_NAMES_ABOVE_ZERO:
        return SAVED_NAMES_ABOVE_ZERO[name]
    return SAVED_NAMES[experiment][name]


def run_path(experiment: str, model: str, sample_id: str, seed: int, name: str,
             temperature: float | None = None) -> Path:
    """The file of one run. Runs at a temperature above zero sit in <model>_t<temperature>/."""
    folder = model if temperature is None else f"{model}_t{temperature}"
    file = f"{sample_id}_seed{seed}_{saved_name(experiment, name, temperature)}.json"
    return OUTPUTS / FOLDERS[experiment] / "runs" / folder / file


def capture_path(model: str, sample_id: str) -> Path:
    """The attention capture of the scenario run of seed 0 (Section 5.3)."""
    return OUTPUTS / "attention" / "captures" / model / f"{sample_id}_seed0_scenario.json"


def load_values(path: Path) -> np.ndarray | None:
    """The forecast values of a saved run, or None if it does not exist."""
    return ForecastResult.load(path).values() if path.exists() else None


async def run_once(path: Path, horizon: int, generate) -> ForecastResult:
    """The run saved at `path`, generated and saved first if it does not exist. `generate` is a
    coroutine function returning a ForecastResult or the forecast values. A run that raises is
    saved with NaN values and the error, so it is never retried silently."""
    if path.exists():
        return ForecastResult.load(path)
    label = re.sub(r"^.*_seed\d+_", "", path.stem)  # the name of the prompt in the run file
    try:
        out = await generate()
        if not isinstance(out, ForecastResult):
            out = ForecastResult(np.asarray(out, dtype=float).reshape(-1, 1), "", 0.0, 0,
                                 parse_strategy="chunked", meta={"arm": label})
    except Exception as e:  # any failure of a call is recorded
        print(f"[failed] {path.name}: {type(e).__name__}: {e}")
        out = ForecastResult(np.full((horizon, 1), math.nan), "", 0.0, 0,
                             parse_strategy=f"failed:{type(e).__name__}",
                             meta={"arm": label, "failure": f"{type(e).__name__}: {e}"})
    out.save(path)
    return out


async def gather(coroutines, limit: int) -> list:
    """Runs the coroutines with at most `limit` at a time, in order."""
    semaphore = asyncio.Semaphore(limit)

    async def bounded(c):
        async with semaphore:
            return await c
    return await asyncio.gather(*(bounded(c) for c in coroutines))


def write_log(experiment: str, model: str, config, log: dict, name: str | None = None) -> Path:
    """outputs/<experiment>/logs/<name>.json (name defaults to the model): the model, its decoding
    settings, and the log."""
    log = {"model": model, "model_id": str(config.model_id), "temperature": float(config.temperature),
           "top_p": float(config.top_p), **log}
    path = OUTPUTS / FOLDERS[experiment] / "logs" / f"{name or model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2))
    return path
