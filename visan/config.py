"""Paths of the repository, and the configs in configs/."""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"


def model_config(name: str):
    """configs/model/<name>.yaml: endpoint, decoding settings, and response cache of one MLLM."""
    return OmegaConf.load(ROOT / "configs" / "model" / f"{name}.yaml")


def dataset_config(name: str):
    """configs/dataset/<name>.yaml, with its data folder as an absolute path."""
    cfg = OmegaConf.load(ROOT / "configs" / "dataset" / f"{name}.yaml")
    cfg.data_dir = str(ROOT / cfg.data_dir)
    return cfg
