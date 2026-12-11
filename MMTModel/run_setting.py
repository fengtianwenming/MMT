"""Training entry point using caller-provided, preprocessed data loaders."""

from pathlib import Path
from typing import Any

import lightning as L
from torch.utils.data import DataLoader

from .AutoModel import MMTAutoModel
from .Config import Config


def train(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any] | None = None,
    *,
    config: Config | None = None,
    checkpoint_path: str | Path | None = None,
    precision: str = "16-mixed",
    accelerator: str = "auto",
    devices: str | int | list[int] = "auto",
) -> MMTAutoModel:
    """Fit MMT on externally prepared loaders and return the trained wrapper.

    Each loader must yield ``(x, y)`` or ``(x, y, mask)``. The mask is
    accepted for compatibility with validation data and is ignored by the
    training loss, matching the original training behavior. By default,
    Lightning logging and checkpointing are disabled and no files are written.
    A checkpoint is saved only when ``checkpoint_path`` is supplied.
    """
    training_config = config or Config()
    L.seed_everything(training_config.seed, workers=True)
    model = MMTAutoModel(training_config)
    trainer = L.Trainer(
        max_epochs=training_config.max_epoch,
        log_every_n_steps=4,
        accelerator=accelerator,
        devices=devices,
        strategy="auto",
        precision=precision,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(checkpoint), weights_only=True)

    return model
