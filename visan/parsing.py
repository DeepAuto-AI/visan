"""Parsing a forecast reply into numbers."""
from __future__ import annotations
import math
import re

_NUM_PAYLOAD = (
    r"[-+]?(?:"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"   # thousands-grouped: 1,234 / 1,234.56 / 1,234,567
    r"|\d+(?:\.\d+)?"                  # plain int or decimal
    r"|\.\d+"                          # leading-bare decimal
    r")(?:[eE][-+]?\d+)?"
)
_LINE_NUM = re.compile(r"^\s*(?:\d+\s*[.):]\s+)?(" + _NUM_PAYLOAD + r")\s*[,;]?\s*$")
_ANY_NUM = re.compile(_NUM_PAYLOAD)


def parse_forecast(raw: str, horizon: int) -> tuple[list[float], str]:
    """Parse raw LLM output into exactly `horizon` floats.

    Strategy ladder:
      1. strict_numeric (line-per-value) — every non-empty line is a single
         numeric value (optionally preceded by `N. ` / `N) ` / `N: ` list
         prefix). Returns when >= horizon values recovered.
      2. strict_numeric (comma-separated) — the entire (think-stripped) text
         consists only of numbers separated by whitespace, commas, or
         semicolons. Returns when >= horizon values recovered.
      3. greedy — extract every number anywhere in the text. NaN-pad if
         fewer than horizon are recovered (strategy = `partial:N/H:greedy`).
    Raises ValueError on empty input or zero numbers recovered.
    """
    if raw is None or not raw.strip():
        raise ValueError("empty output")
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.IGNORECASE | re.DOTALL)
    strict: list[float] = []
    strict_ok = True
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _LINE_NUM.match(s)
        if not m:
            strict_ok = False
            break
        try:
            strict.append(float(m.group(1).replace(",", "")))
        except ValueError:
            strict_ok = False
            break
    if strict_ok and len(strict) >= horizon:
        return strict[:horizon], "strict_numeric"
    stripped = text.strip()
    if stripped:
        matches = list(_ANY_NUM.finditer(stripped))
        if matches and len(matches) >= horizon:
            last_end = 0
            csv_ok = True
            for m in matches:
                if not re.fullmatch(r"[\s,;]*", stripped[last_end:m.start()]):
                    csv_ok = False
                    break
                last_end = m.end()
            if csv_ok and re.fullmatch(r"[\s,;]*", stripped[last_end:]):
                vals = [float(m.group().replace(",", "")) for m in matches]
                return vals[:horizon], "strict_numeric"
    vals = [float(m.group().replace(",", "")) for m in _ANY_NUM.finditer(text)]
    if not vals:
        raise ValueError("no numbers recovered")
    if len(vals) >= horizon:
        return vals[:horizon], "greedy"
    return vals + [math.nan] * (horizon - len(vals)), f"partial:{len(vals)}/{horizon}:greedy"
