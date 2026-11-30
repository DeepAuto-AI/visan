"""An attention function that materializes only the last-row attention weights (Appendix D).

The eager attention of Hugging Face Transformers materializes the full [B, H, T, T] weights of a
layer. For Qwen3.5 at v = 720 (up to 8,262 tokens and 32 heads) that is up to about 8 GiB in 32-bit
floating point on top of the model. This function:

  - computes the attention output with scaled dot-product attention (SDPA), which never
    materializes the full matrix;
  - separately computes the weights of the last query position only,
    softmax(Q[-1:] K^T * scaling) in 32-bit floating point, of shape [B, H, 1, T] (about 1 MB).

Its second output is therefore [B, H, 1, T]. The LastRowCapture hook of capture.py slices the last
query row, which leaves this tensor unchanged, so the hook reads the same data.

Register it with

    from visan.attention.last_row import register_last_row_capture
    register_last_row_capture()

and load the model with attn_implementation="last_row_capture".
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Each key or value head repeated n_rep times (grouped-query attention), as
    transformers.models.qwen3_5_moe.repeat_kv does."""
    if n_rep == 1:
        return x
    B, H_kv, T, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, T, D).reshape(B, H_kv * n_rep, T, D)


def last_row_capture_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """The attention output by SDPA, [B, T, H, D] as eager attention returns it, and the softmax
    weights of the last query position, [B, H, 1, T], for the LastRowCapture hook of capture.py."""
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)

    # SDPA applies the causal mask itself; an explicit mask is passed only to a non-causal layer.
    is_causal = bool(kwargs.get("is_causal", True))
    if attention_mask is not None and not is_causal:
        sdpa_mask = attention_mask
        sdpa_is_causal = False
    else:
        sdpa_mask = None
        sdpa_is_causal = True

    attn_output = F.scaled_dot_product_attention(
        query,
        key_states,
        value_states,
        attn_mask=sdpa_mask,
        dropout_p=dropout if module.training else 0.0,
        is_causal=sdpa_is_causal,
        scale=scaling,
    )
    attn_output = attn_output.transpose(1, 2).contiguous()

    q_last = query[:, :, -1:, :]
    scores_last = torch.matmul(q_last, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        m = attention_mask[..., -1:, :]
        scores_last = scores_last + m
    weights_last = F.softmax(scores_last, dim=-1, dtype=torch.float32).to(query.dtype)

    return attn_output, weights_last


def register_last_row_capture(name: str = "last_row_capture") -> None:
    """Register the custom attention interface under `name`. Idempotent."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if name in ALL_ATTENTION_FUNCTIONS.valid_keys():
        return
    ALL_ATTENTION_FUNCTIONS.register(name, last_row_capture_attention)
