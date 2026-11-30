"""Registers EXAONE-4.5's text config with Hugging Face Transformers.

The Transformers build of requirements.txt names EXAONE-4.5's text submodule "exaone4_5_text"
without registering that model type, so loading the checkpoint raises
KeyError: 'exaone4_5_text'. apply() registers "exaone4_5_text" with a subclass of EXAONE-4's
config and with EXAONE-4's model class, Exaone4Model. Call it before Transformers or vLLM reads
an EXAONE-4.5 config.
"""
from __future__ import annotations


def _build_text_config_class():
    """Exaone4Config for EXAONE-4.5's text model. A text config that lists more layer types than
    layers, which Exaone4Config rejects, has its list cut to num_hidden_layers."""
    from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

    class Exaone4_5_TextConfig(Exaone4Config):
        model_type = "exaone4_5_text"

        def __post_init__(self, **kwargs):
            n = getattr(self, "num_hidden_layers", None)
            lt = getattr(self, "layer_types", None)
            if n is not None and lt is not None and len(lt) > n:
                self.layer_types = list(lt)[:n]
            super().__post_init__(**kwargs)

    return Exaone4_5_TextConfig


def apply() -> None:
    """Registers "exaone4_5_text" with AutoConfig and AutoModel, if it is not registered yet."""
    from transformers.models.auto.configuration_auto import (
        CONFIG_MAPPING,
        CONFIG_MAPPING_NAMES,
    )
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    from transformers.models.exaone4.modeling_exaone4 import Exaone4Model

    if "exaone4_5_text" in CONFIG_MAPPING_NAMES:
        return

    Exaone4_5_TextConfig = _build_text_config_class()

    CONFIG_MAPPING_NAMES["exaone4_5_text"] = "Exaone4_5_TextConfig"
    try:
        CONFIG_MAPPING.register("exaone4_5_text", Exaone4_5_TextConfig, exist_ok=True)
    except TypeError:
        CONFIG_MAPPING.register("exaone4_5_text", Exaone4_5_TextConfig)

    MODEL_MAPPING_NAMES["exaone4_5_text"] = "Exaone4Model"
    from transformers.models.auto.modeling_auto import MODEL_MAPPING
    try:
        MODEL_MAPPING.register(Exaone4_5_TextConfig, Exaone4Model, exist_ok=True)
    except TypeError:
        MODEL_MAPPING.register(Exaone4_5_TextConfig, Exaone4Model)
