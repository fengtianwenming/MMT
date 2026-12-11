"""Lightning training wrapper for the MMT forecasting model."""

from typing import Any

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

from Components import load_balancing_loss_func
from .Config import Config
from .MMTSturct import MixedAttentionMoEModel


def _unpack_batch(
    batch: Any,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
        raise ValueError("Each batch must contain (x, y) or (x, y, mask).")

    x, y = batch[:2]
    mask = batch[2] if len(batch) == 3 else None
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("Batch inputs and targets must be torch tensors.")
    if x.ndim != 3 or x.shape[1:] != (seq_len, 4):
        raise ValueError(f"Input tensors must have shape [batch, {seq_len}, 4].")
    if y.ndim != 2 or y.shape != (x.shape[0], seq_len):
        raise ValueError(f"Targets must have shape [batch, {seq_len}].")
    if mask is not None and not isinstance(mask, torch.Tensor):
        raise TypeError("A batch mask must be a torch tensor when provided.")
    if mask is not None and mask.shape != y.shape:
        raise ValueError("A batch mask must have the same shape as its target.")
    return x, y, mask


class MMTAutoModel(L.LightningModule):
    """Model, loss, metrics, and optimizer settings for Lightning."""

    def __init__(self, config: Config | dict[str, Any] | None = None):
        super().__init__()
        if config is None:
            self.config = Config()
        elif isinstance(config, Config):
            self.config = config
        else:
            self.config = Config.model_validate(config)
        self.model_config = self.config.model_struct_config
        self.lr = self.config.lr
        self.num_experts = self.model_config.num_experts
        self.top_k = self.model_config.top_k
        self.model: nn.Module = MixedAttentionMoEModel(self.model_config)
        self.criterion = nn.SmoothL1Loss()
        self.save_hyperparameters({"config": self.config.model_dump()})

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(x)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y, _ = _unpack_batch(batch, self.config.seq_len)
        y_hat, moe_logits = self.model(x)
        if y_hat.shape != y.shape:
            raise ValueError(
                f"Model output shape {tuple(y_hat.shape)} does not match "
                f"target shape {tuple(y.shape)}."
            )

        prediction_loss = self.criterion(y_hat, y)
        moe_loss = load_balancing_loss_func(
            moe_logits,
            num_experts=self.num_experts,
            top_k=self.top_k,
        )
        total_loss = prediction_loss + 0.03 * moe_loss
        self.log("train/loss", prediction_loss, on_step=True, on_epoch=False, prog_bar=True)
        self.log("train/moe_loss", moe_loss, on_step=True, on_epoch=False)
        return total_loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        x, y, mask = _unpack_batch(batch, self.config.seq_len)
        y_hat, _ = self.model(x)
        if y_hat.shape != y.shape:
            raise ValueError(
                f"Model output shape {tuple(y_hat.shape)} does not match "
                f"target shape {tuple(y.shape)}."
            )

        prediction_length = self.config.pred_len
        y = y[:, -prediction_length:]
        y_hat = y_hat[:, -prediction_length:]
        if mask is not None:
            mask = mask[:, -prediction_length:].to(dtype=y_hat.dtype)
            y = y * mask
            y_hat = y_hat * mask

        self.log("val/mae", F.l1_loss(y_hat, y), on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/mse", F.mse_loss(y_hat, y), on_epoch=True, sync_dist=True)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.max_epoch,
            eta_min=1e-8,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
