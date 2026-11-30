"""Section 5.3: attention captures of the diagnostic (Table 3, Appendix D).

For each of the 400 samples of Section 5.2, the scenario run of seed 0 (experiments/drift.py) is
replayed without generation: its saved reply is appended to the chat-templated paired-run prompt,
and for each v in {1, 50, 100, 200, 400, 720}, one forward pass of Hugging Face Transformers over
[prompt | reply tokens before value v] records the last-row attention weights of every layer.
The mass of a layer is the head-averaged sum of these weights over the scenario tokens.

Loading (Appendix D): Llama-4-Scout loads the BF16 checkpoint that vLLM quantizes to FP8, and
EXAONE-4.5 the FP8 checkpoint that vLLM serves, both with eager attention. Qwen3.5 loads its BF16
base, because Transformers leaves the expert feed-forward weights of the FP8 checkpoint at random
initialization, with the last-row attention function of visan/attention/last_row.py.

Each capture is outputs/attention/captures/<model>/<sample>_seed0_scenario.json:
    {"sample_id", "seed": 0, "horizon": 720, "skip_reason",
     "per_v": [{"value_index": v, "available", "per_layer_mass", "seq_len_total": T(v),
                "scenario_span": [start, end], "n_layers", "skip_reason"}, ...]}
A probe is unavailable when a check fails (no scenario tokens, value positions out of order, a
value token that is not numeric, a mass outside [0, 1]) or its forward pass raises; Table 3
uses only available probes. Captures that exist are skipped.

    python -m experiments.attention llama4_scout     (no vLLM server; the model uses all visible GPUs)
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import torch

from visan.attention.capture import LastRowCapture, scenario_token_span, value_token_starts
from visan.attention.exaone_patch import apply as register_exaone
from visan.config import model_config
from visan.data import drift_samples
from visan.forecaster import ForecastResult
from visan.prompts import paired_run_prompt
from visan.runs import capture_path, run_path, write_log

PROBED_V = [1, 50, 100, 200, 400, 720]
SEED = 0
HORIZON = 720


def load_model(config):
    """The tokenizer and model of the diagnostic, sharded over the visible GPUs."""
    import transformers
    from visan.attention.last_row import register_last_row_capture

    register_exaone()  # before any EXAONE-4.5 config is read
    model_id = str(config.model_id)
    is_qwen = "qwen3.5" in model_id.lower()
    if is_qwen:
        model_id = model_id.removesuffix("-FP8")
        register_last_row_capture()
    token = os.environ.get("HF_TOKEN")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=token)
    # GPU 0 also holds the inputs and activations; scripts/run_open_weight.sh raises both caps
    # for the 244 GB BF16 Qwen3.5.
    gpu0, other = int(os.environ.get("ATTN_GPU0_GIB", "24")), int(os.environ.get("ATTN_OTHER_GIB", "32"))
    max_memory = {i: f"{gpu0 if i == 0 else other} GiB" for i in range(max(1, torch.cuda.device_count()))}
    offload = os.environ.get("ATTN_OFFLOAD_FOLDER", f"/tmp/attention_offload_{os.getpid()}")
    os.makedirs(offload, exist_ok=True)
    errors = []
    for cls in (transformers.AutoModelForImageTextToText, transformers.AutoModelForCausalLM):
        try:
            model = cls.from_pretrained(model_id, torch_dtype="auto", device_map="balanced",
                                        attn_implementation="last_row_capture" if is_qwen else "eager",
                                        max_memory=max_memory, offload_folder=offload,
                                        trust_remote_code=True, token=token)
            break
        except Exception as e:  # a text-only checkpoint has no image-text class
            errors.append(f"{cls.__name__}: {type(e).__name__}: {e}")
    else:
        raise RuntimeError(f"could not load {model_id}: {errors}")
    model.eval()
    if is_qwen:
        # accelerate's dispatch can drop the registered function; set it on every attention layer.
        register_last_row_capture()
        if model.config._attn_implementation != "last_row_capture":
            model.config._attn_implementation = "last_row_capture"
            for sub in ("text_config", "vision_config"):
                sub_config = getattr(model.config, sub, None)
                if sub_config is not None and hasattr(sub_config, "_attn_implementation"):
                    sub_config._attn_implementation = "last_row_capture"
        for name, module in model.named_modules():
            config_of = getattr(module, "config", None)
            if name.endswith(".self_attn") and config_of is not None:
                config_of._attn_implementation = "last_row_capture"
    return model, tokenizer


def chat_text(tokenizer, prompt: str) -> str:
    """The chat-templated prompt, as vLLM builds it for a chat request."""
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         add_generation_prompt=True, tokenize=False)


def unavailable(v: int, reason: str) -> dict:
    return {"value_index": v, "available": False, "per_layer_mass": [], "seq_len_total": 0,
            "scenario_span": [0, 0], "n_layers": 0, "skip_reason": reason}


def starts_look_right(starts: list[int], reply: str, tokenizer) -> bool:
    """The value positions are non-decreasing, and the token of the first one does not start
    with a character that cannot begin a number."""
    if not starts or starts != sorted(starts) or starts[0] < 0:
        return False
    ids = tokenizer(reply, add_special_tokens=False)["input_ids"]
    if starts[0] >= len(ids):
        return False
    head = tokenizer.decode([ids[starts[0]]], skip_special_tokens=False).lstrip()[:1]
    return head in "0123456789.+-"  # an empty head (a whitespace token) passes


def capture(model, tokenizer, sample: dict, reply: str) -> dict:
    """The capture record of one sample (see the module docstring)."""
    record = {"sample_id": sample["sample_id"], "seed": SEED, "horizon": HORIZON, "per_v": [],
              "skip_reason": None}

    def skip(reason: str) -> dict:
        record["skip_reason"] = reason
        record["per_v"] = [unavailable(v, reason) for v in PROBED_V]
        return record

    if not reply:
        return skip("empty_raw_output")
    text = chat_text(tokenizer, paired_run_prompt(sample["history"], sample["scenario_text"], HORIZON))
    try:
        start, end = scenario_token_span(tokenizer, text, sample["scenario_text"])
        starts = value_token_starts(reply, HORIZON, tokenizer)
    except Exception as e:
        return skip(f"alignment_error:{type(e).__name__}")
    if not starts_look_right(starts, reply, tokenizer):
        return skip("value_token_starts_sanity_failed")

    prompt_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    reply_ids = tokenizer(reply, return_tensors="pt", add_special_tokens=False).input_ids[0]
    device = next(model.parameters()).device
    n_layers = None
    for v in PROBED_V:
        if v > len(starts):
            record["per_v"].append(unavailable(v, "v_exceeds_generated_values"))
            continue
        input_ids = torch.cat([prompt_ids, reply_ids[:starts[v - 1]]]).unsqueeze(0).to(device)
        try:
            with LastRowCapture(model) as cap, torch.inference_mode():
                model(input_ids=input_ids, use_cache=False, output_attentions=False)
        except Exception as e:  # recorded in the capture
            record["per_v"].append({**unavailable(v, f"forward_error:{type(e).__name__}"),
                                    "error_message": f"{type(e).__name__}: {e}"})
            continue
        finally:
            del input_ids
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        layers = sorted(cap.captures)
        if not layers or (n_layers is not None and len(layers) != n_layers):
            reason = "no_attention_captured" if not layers else "n_layers_inconsistent"
            record["per_v"].append(unavailable(v, reason))
            continue
        n_layers = len(layers)
        # The mass of a layer: its last-row weights, averaged over heads, summed over the scenario.
        head_means = [cap.captures[i][0, :, 0, :].mean(dim=0).numpy() for i in layers]
        masses = [float(h[start:end].sum()) for h in head_means]
        if any(end > h.shape[0] for h in head_means) or any(not -1e-6 <= m <= 1 + 1e-6 for m in masses):
            record["per_v"].append(unavailable(v, "mass_sanity_failed"))
            continue
        record["per_v"].append({"value_index": v, "available": True, "per_layer_mass": masses,
                                "seq_len_total": int(prompt_ids.numel() + starts[v - 1]),
                                "scenario_span": [start, end], "n_layers": n_layers,
                                "skip_reason": None})
    return record


def main(model_name: str, max_samples: int | None) -> None:
    config = model_config(model_name)
    samples = drift_samples()[:max_samples]
    model, tokenizer = load_model(config)
    counts: dict[str, int] = {}
    for i, sample in enumerate(samples):
        path = capture_path(model_name, sample["sample_id"])
        if path.exists():
            continue
        run = run_path("drift", model_name, sample["sample_id"], SEED, "S")
        reply = (ForecastResult.load(run).raw_output or "").strip() if run.exists() else ""
        record = capture(model, tokenizer, sample, reply)
        for probe in record["per_v"]:
            key = "available" if probe["available"] else probe["skip_reason"]
            counts[key] = counts.get(key, 0) + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
        if i == 0 and record["skip_reason"] is None and not any(p["available"] for p in record["per_v"]):
            raise RuntimeError(f"the first sample has no available probe: {counts}")
    write_log("attention", model_name, config, {"n_samples": len(samples), "probes": counts})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="llama4_scout, qwen3_5_122b_a10b, or exaone4_5_33b")
    ap.add_argument("--max-samples", type=int, default=None, help="only the first samples (a smoke test)")
    args = ap.parse_args()
    main(args.model, args.max_samples)
