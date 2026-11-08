"""Train the six-camera RT-VLA student from cached OmniDrive supervision."""

import os
import logging
import sys

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from pytorch_lightning.loggers import WandbLogger
from lightning_fabric.plugins.environments import LightningEnvironment

from simlingo_base_training.config import TrainConfig
from simlingo_base_training.utils.logging_project import setup_logging


def single_device_plugins(devices):
    """A one-process run must not inherit an allocation's Slurm task count."""
    return [LightningEnvironment()] if devices == 1 else None


def repair_closed_console_streams():
    """Sequential Hydra runs may inherit a Lightning handler to the last log."""
    loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
    for logger in loggers:
        if not isinstance(logger, logging.Logger):
            continue
        for handler in logger.handlers:
            if (isinstance(handler, logging.StreamHandler)
                    and not isinstance(handler, logging.FileHandler)
                    and getattr(handler.stream, "closed", False)):
                handler.acquire()
                try:
                    # setStream() flushes the already-closed stream first.
                    handler.stream = sys.stderr
                finally:
                    handler.release()


def _load_weights(model, path: str) -> None:
    if os.path.isdir(path):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        state = get_fp32_state_dict_from_zero_checkpoint(path)
    else:
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state)
    if any(key.startswith("module.") for key in state):
        state = {key[len("module.") :]: value for key, value in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[nuScenes] weights loaded; missing={len(missing)}, unexpected={len(unexpected)}")


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    repair_closed_console_streams()
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)
    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"

    data_module = hydra.utils.instantiate(cfg.data_module)
    model = hydra.utils.instantiate(cfg.model)
    if cfg.weights:
        _load_weights(model, cfg.weights)

    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"
    print(OmegaConf.to_yaml(cfg))
    setup_logging(cfg)
    loggers = []
    if not cfg.debug and cfg.enable_wandb:
        loggers.append(
            WandbLogger(
                project=cfg.wandb_project,
                name=cfg.wandb_name,
                id=cfg.wandb_name,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath="./checkpoints",
        filename="{epoch:03d}",
        monitor="val/l2_3s",
        mode="min",
        save_top_k=cfg.checkpoint_save_top_k,
        save_last=True,
        every_n_epochs=cfg.checkpoint_every_n_epochs,
        auto_insert_metric_name=False,
    )
    callbacks = [checkpoint, ModelSummary(max_depth=3)]
    if not cfg.debug and cfg.enable_wandb:
        callbacks.append(LearningRateMonitor(logging_interval="step"))

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = cfg.gpus if accelerator == "gpu" else 1
    strategy = cfg.strategy
    if devices == 1 and strategy in ("ddp", "deepspeed_stage_2"):
        strategy = "auto"
    elif strategy == "deepspeed_stage_2":
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2,
            loss_scale=cfg.fp16_loss_scale,
            logging_batch_size_per_gpu=cfg.data_module.batch_size,
        )

    trainer = Trainer(
        # One explicitly requested GPU is one process, even inside an salloc
        # shell that inherited unrelated --ntasks/SLURM_NTASKS settings.
        plugins=single_device_plugins(devices),
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        precision=cfg.precision if accelerator == "gpu" else "32-true",
        callbacks=callbacks,
        logger=loggers,
        max_epochs=cfg.max_epochs,
        check_val_every_n_epoch=cfg.val_every_n_epochs,
        limit_train_batches=cfg.limit_train_batches,
        limit_val_batches=cfg.limit_val_batches,
        accumulate_grad_batches=cfg.accumulate_grad_batches,
        gradient_clip_val=1.0,
        log_every_n_steps=20,
        sync_batchnorm=devices != 1,
    )
    resume = cfg.resume_path if cfg.resume and cfg.resume_path else None
    trainer.fit(model, data_module, ckpt_path=resume)


if __name__ == "__main__":
    main()
