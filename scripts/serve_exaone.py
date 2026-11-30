#!/usr/bin/env python
"""`vllm serve` for EXAONE-4.5, with its text config registered first.

The Transformers build of requirements.txt names EXAONE-4.5's text submodule "exaone4_5_text"
without registering that model type, so loading the checkpoint raises
KeyError: 'exaone4_5_text'. visan.attention.exaone_patch.apply() registers it; this wrapper
applies it and then runs the vLLM command line unchanged.

Usage (from the repository root; replaces `vllm`)::
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/serve_exaone.py serve LGAI-EXAONE/EXAONE-4.5-33B-FP8 \\
        --tensor-parallel-size 4 --port 8000 --dtype auto --max-model-len 32768 \\
        --gpu-memory-utilization 0.80 --trust-remote-code
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visan.attention.exaone_patch import apply as register_exaone
register_exaone()

from vllm.entrypoints.cli.main import main as _vllm_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(_vllm_main() or 0)
