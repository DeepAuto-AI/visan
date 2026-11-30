"""Sends a prompt to an MLLM and parses the forecast.

The open-weight MLLMs are served by vLLM and GPT-5.1 and Gemini-3-Flash are reached through
OpenRouter, both through the OpenAI client (the base_url of the model config). Every reply is
cached under a hash of the exact request, so a repeated call returns the same result.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .config import ROOT
from .parsing import parse_forecast
from .prompts import Prompt

load_dotenv()  # OPENROUTER_API_KEY may come from a .env file


@dataclass
class ForecastResult:
    trajectory: np.ndarray  # shape (H, 1), NaN where a value did not parse
    raw_output: str
    latency_s: float
    token_count: int
    prompt_tokens: int = 0
    parse_strategy: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON has no NaN or infinity: a missing value is null, an infinite one "inf" or "-inf"."""
        t = np.asarray(self.trajectory, dtype=float)
        values = [None if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v
                  for v in map(float, t.flatten())]
        return {"shape": list(t.shape), "trajectory": values, "raw_output": self.raw_output,
                "latency_s": float(self.latency_s), "token_count": int(self.token_count),
                "prompt_tokens": int(self.prompt_tokens), "parse_strategy": self.parse_strategy,
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "ForecastResult":
        values = [math.nan if v is None else float(v) for v in d["trajectory"]]
        fields = {k: v for k, v in d.items() if k != "shape"}
        return cls(**{**fields, "trajectory": np.asarray(values, dtype=float).reshape(d["shape"])})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "ForecastResult":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def values(self) -> np.ndarray:
        return np.asarray(self.trajectory, dtype=float).flatten()


class Forecaster:
    def __init__(self, config):
        from openai import AsyncOpenAI
        self.config = config
        self.model_id = str(config.model_id)
        self.temperature = float(config.temperature)
        self.top_p = float(config.top_p)
        self.tokens_per_value = int(config.get("max_tokens_per_value", 10))
        self.cache_dir = ROOT / config.get("cache_dir", f"outputs/cache/{config.name}")
        api_key = config.get("api_key_literal") or os.environ.get(
            config.get("api_key_env", "OPENROUTER_API_KEY"), "EMPTY")
        self.client = AsyncOpenAI(base_url=config.base_url, api_key=api_key,
                                  timeout=float(config.get("timeout_s", 120.0)),
                                  max_retries=int(config.get("max_retries", 2)))

    def token_budget(self, horizon: int) -> int:
        """10 tokens for each forecast value (Appendix C), plus 32."""
        return horizon * self.tokens_per_value + 32

    def _cache_key(self, prompt: Prompt, seed: int, max_new: int) -> str:
        h = hashlib.sha256()
        if prompt.image is None:
            h.update(self.model_id.encode())
            h.update(b"\0")
            h.update(prompt.text.encode())
            h.update(f"\0{seed}\0{self.temperature}\0{self.top_p}".encode())
            h.update(f"\0max_new_tokens={max_new!r}".encode())
        else:
            h.update(self.model_id.encode() + b"\0IMG\0" + prompt.image + b"\0" + prompt.text.encode())
            h.update(f"\0{seed}\0mnew={max_new}\0t={self.temperature}\0tp={self.top_p}".encode())
        return h.hexdigest()

    async def forecast(self, prompt: Prompt, horizon: int, seed: int,
                       max_new: int | None = None) -> ForecastResult:
        """One call: the forecast of `horizon` values for `prompt`."""
        max_new = self.token_budget(horizon) if max_new is None else max_new
        cached = self.cache_dir / f"{self._cache_key(prompt, seed, max_new)}.json"
        if cached.exists():
            return ForecastResult.load(cached)
        content = prompt.text if prompt.image is None else [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + base64.b64encode(prompt.image).decode()}},
            {"type": "text", "text": prompt.text}]
        start = time.time()
        reply = await self.client.chat.completions.create(
            model=self.model_id, messages=[{"role": "user", "content": content}],
            temperature=self.temperature, top_p=self.top_p, max_tokens=max_new, seed=seed,
            # The thinking mode of the open-weight models is off (vLLM reads chat_template_kwargs);
            # OpenRouter receives reasoning effort "none".
            extra_body={"chat_template_kwargs": {"enable_thinking": False},
                        "reasoning": {"effort": "none", "exclude": True}})
        result = self._parse(reply, horizon, time.time() - start)
        result.save(cached)
        return result

    def _parse(self, reply, horizon: int, latency: float) -> ForecastResult:
        if not reply.choices:
            return ForecastResult(np.full((horizon, 1), np.nan), "", latency, 0,
                                  parse_strategy="failed:empty_choices")
        text = reply.choices[0].message.content or ""
        usage = reply.usage
        try:
            values, strategy = parse_forecast(text, horizon)
        except ValueError:
            values, strategy = [math.nan] * horizon, "failed"
        return ForecastResult(np.asarray(values).reshape(-1, 1), text, latency,
                              int(getattr(usage, "completion_tokens", 0) or 0),
                              prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                              parse_strategy=strategy)

    async def forecast_in_chunks(self, make_prompt, horizon: int, chunk: int, seed: int) -> np.ndarray:
        """A run of `horizon` values in chunks of `chunk` steps. make_prompt(earlier, k) gives the
        prompt for the next k values after the values `earlier` of the previous chunks (None for
        the first chunk). With chunk = horizon, the run is one call."""
        values: list[float] = []
        for j in range(math.ceil(horizon / chunk)):
            k = min(chunk, horizon - len(values))
            earlier = np.asarray(values, dtype=float) if values else None
            result = await self.forecast(make_prompt(earlier, k), k, seed=seed * 1009 + j,
                                         max_new=self.token_budget(k))
            chunk_values = result.values()[:k]
            values += chunk_values.tolist() + [math.nan] * (k - chunk_values.size)
        return np.asarray(values, dtype=float)
