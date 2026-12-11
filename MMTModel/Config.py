# -*- coding: utf-8 -*-
"""Model and training configuration for the public MMT implementation."""

from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from Components import MHPTConfig


class ModelConfig(BaseModel):
    model_dim: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    ff_dim: int
    num_experts: int
    top_k: int
    pri_dim: int
    pred_len: int
    patch_len: int
    mhpt_dict: dict
    token_mask_rate: float = 0.1
    _mhpt_config: MHPTConfig = PrivateAttr()

    @model_validator(mode="after")
    def build_mhpt_config(self):
        required_keys = (
            "num_stages",
            "layers_per_stage",
            "dims",
            "nheads",
            "dim_feedforwards",
        )
        missing_keys = [key for key in required_keys if key not in self.mhpt_dict]
        if missing_keys:
            raise ValueError(f"mhpt_dict is missing required keys: {missing_keys}")
        self._mhpt_config = MHPTConfig(**self.mhpt_dict)
        return self


class Config(BaseModel):
    """Training options independent of any dataset or preprocessing pipeline."""

    model_struct_config: ModelConfig = Field(default_factory=lambda: config_tiny.model_copy(deep=True))
    seq_len: Literal[768] = 768
    lr: float = Field(default=5e-5, gt=0)
    max_epoch: int = Field(default=1, gt=0)
    seed: int = 42

    @property
    def pred_len(self) -> int:
        """Prediction block length configured by the selected model preset."""
        return self.model_struct_config.pred_len


config_tiny = ModelConfig(
    num_layers=4,
    model_dim=256,
    ff_dim=256,
    num_experts=16,
    top_k=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    pred_len=96,
    pri_dim=32,
    patch_len=24,
    mhpt_dict={
        "num_stages": 4,
        "layers_per_stage": [2, 2, 1, 1],
        "dims": [32, 128, 128, 256],
        "nheads": [1, 2, 4, 4],
        "dim_feedforwards": [64, 128, 256, 256],
        "factors": [4, 2, 2],
    },
)

config_lit = ModelConfig(
    num_layers=4,
    model_dim=384,
    ff_dim=384,
    num_experts=16,
    top_k=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    pred_len=96,
    pri_dim=32,
    patch_len=24,
    mhpt_dict={
        "num_stages": 4,
        "layers_per_stage": [2, 2, 1, 1],
        "dims": [32, 128, 192, 384],
        "nheads": [1, 2, 4, 4],
        "dim_feedforwards": [64, 128, 256, 384],
        "factors": [4, 2, 2],
    },
)

config_std = ModelConfig(
    num_layers=4,
    model_dim=512,
    ff_dim=512,
    num_experts=16,
    top_k=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    pred_len=96,
    pri_dim=32,
    patch_len=24,
    mhpt_dict={
        "num_stages": 4,
        "layers_per_stage": [2, 2, 1, 1],
        "dims": [32, 128, 256, 512],
        "nheads": [1, 2, 4, 4],
        "dim_feedforwards": [64, 128, 256, 512],
        "factors": [4, 2, 2],
    },
)

config_l = ModelConfig(
    num_layers=6,
    model_dim=768,
    ff_dim=768,
    num_experts=16,
    top_k=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    pred_len=96,
    pri_dim=64,
    patch_len=24,
    mhpt_dict={
        "num_stages": 4,
        "layers_per_stage": [3, 2, 2, 1],
        "dims": [64, 256, 512, 768],
        "nheads": [1, 2, 4, 8],
        "dim_feedforwards": [128, 256, 512, 768],
        "factors": [4, 2, 2],
    },
)

config_xl = ModelConfig(
    num_layers=8,
    model_dim=1024,
    ff_dim=1024,
    num_experts=16,
    top_k=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    pred_len=96,
    pri_dim=64,
    patch_len=24,
    mhpt_dict={
        "num_stages": 4,
        "layers_per_stage": [4, 2, 2, 1],
        "dims": [64, 256, 512, 1024],
        "nheads": [1, 2, 4, 8],
        "dim_feedforwards": [128, 256, 512, 1024],
        "factors": [4, 2, 2],
    },
)

model_config_dict: dict[str, ModelConfig] = {
    "tiny": config_tiny,
    "lit": config_lit,
    "std": config_std,
    "l": config_l,
    "xl": config_xl,
}
