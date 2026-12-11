"""Public model and training API for MMT."""

from .AutoModel import MMTAutoModel
from .Config import (
    Config,
    ModelConfig,
    config_l,
    config_lit,
    config_std,
    config_tiny,
    config_xl,
    model_config_dict,
)
from .MMTSturct import MixedAttentionMoEModel
from .run_setting import train

__all__ = [
    "Config",
    "ModelConfig",
    "MMTAutoModel",
    "MixedAttentionMoEModel",
    "config_tiny",
    "config_lit",
    "config_std",
    "config_l",
    "config_xl",
    "model_config_dict",
    "train",
]
