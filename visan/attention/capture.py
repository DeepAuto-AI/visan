"""The attention capture of the diagnostic (Appendix D).

LastRowCapture         a forward hook on every self-attention layer of the language model that
                       keeps only the last query row of its attention weights
scenario_token_span    the tokens of the scenario in the chat-templated prompt, found through
                       the character offsets of the tokenizer
value_token_starts     for each forecast value, the number of reply tokens before it, so that a
                       forward pass over [prompt | reply tokens before value v] ends where the
                       model emits value v
"""
from __future__ import annotations

import re

import torch

from ..parsing import _ANY_NUM, _LINE_NUM

_THINK = (r"<think>.*?</think>", r"<thinking>.*?</thinking>")


class LastRowCapture:
    """Context manager. On each layer's forward output (hidden, attn_weights, ...), it copies the
    last query row attn_weights[..., -1:, :] to the CPU in 32-bit floats and drops the full
    weights, so only one layer's matrix exists at a time. Vision-encoder layers are skipped."""

    def __init__(self, model, attn_suffix: str = ".self_attn"):
        self.model = model
        self.attn_suffix = attn_suffix
        self.captures: dict[int, torch.Tensor] = {}
        self._handles: list = []
        self._layer_of: dict[int, int] = {}

    def __enter__(self) -> "LastRowCapture":
        layers = []
        for name, module in self.model.named_modules():
            if not name.endswith(self.attn_suffix) or "vision" in name.lower() or "visual" in name.lower():
                continue
            m = re.search(r"\.layers\.(\d+)\.", name)
            if m is not None:
                layers.append((int(m.group(1)), module))
        for index, module in sorted(layers, key=lambda x: x[0]):
            self._layer_of[id(module)] = index
            self._handles.append(module.register_forward_hook(self._hook))
        return self

    def _hook(self, module, _inputs, output):
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            return output
        weights = output[1]
        if not isinstance(weights, torch.Tensor) or weights.ndim != 4:
            return output
        index = self._layer_of.get(id(module), -1)
        if index >= 0:
            self.captures[index] = weights[:, :, -1:, :].detach().to(dtype=torch.float32).cpu()
        return (output[0], None, *output[2:])

    def __exit__(self, *_exc):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def scenario_token_span(tokenizer, chat_text: str, scenario: str) -> tuple[int, int]:
    """Half-open (start, end) token span of `scenario` in `chat_text`."""
    char_start = chat_text.find(scenario)
    if not scenario or char_start < 0:
        raise ValueError("scenario not found in the prompt")
    char_end = char_start + len(scenario)
    offsets = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    inside = [i for i, (s, e) in enumerate(offsets)
              if not (s == 0 and e == 0) and e > char_start and s < char_end]
    if not inside:
        raise ValueError("scenario could not be aligned to tokens")
    return inside[0], inside[-1] + 1


def _value_char_starts(text: str) -> list[int]:
    """Character starts of the forecast values, found as parse_forecast finds them: one value on
    each non-empty line if every line holds one, otherwise every number in the text."""
    starts, offset = [], 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n").strip()
        if stripped:
            m = _LINE_NUM.match(stripped)
            if not m:
                return [m.start() for m in _ANY_NUM.finditer(text)]
            starts.append(offset + line.find(stripped) + m.start(1))
        offset += len(line)
    return starts or [m.start() for m in _ANY_NUM.finditer(text)]


def _map_to_raw(raw: str, stripped: str):
    """Maps a character position of `stripped` (raw without think blocks) back to `raw`."""
    if stripped == raw:
        return lambda c: c
    removed = sorted((m.start(), m.end()) for pattern in _THINK
                     for m in re.finditer(pattern, raw, flags=re.I | re.S))
    kept, raw_pos, stripped_pos = [], 0, 0  # (raw start, raw end, stripped start) of kept text
    for start, end in removed:
        if raw_pos < start:
            kept.append((raw_pos, start, stripped_pos))
            stripped_pos += start - raw_pos
        raw_pos = end
    if raw_pos < len(raw):
        kept.append((raw_pos, len(raw), stripped_pos))

    def to_raw(c: int) -> int:
        for raw_start, raw_end, s_start in kept:
            if s_start <= c <= s_start + (raw_end - raw_start):
                return raw_start + (c - s_start)
        return min(c, len(raw))
    return to_raw


def value_token_starts(raw: str, horizon: int, tokenizer) -> list[int]:
    """For each of the first `horizon` values in the reply `raw`, the number of reply tokens
    before the token that contains its first character."""
    if not raw:
        return []
    text = raw
    for pattern in _THINK:
        text = re.sub(pattern, "", text, flags=re.I | re.S)
    char_starts = _value_char_starts(text)[:horizon]
    if not char_starts:
        return []
    to_raw = _map_to_raw(raw, text)
    offsets = tokenizer(raw, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    starts, t = [], 0
    for c in (to_raw(c) for c in char_starts):
        while t < len(offsets) and offsets[t][1] <= c:
            t += 1
        starts.append(min(t, len(offsets)))
    return starts
