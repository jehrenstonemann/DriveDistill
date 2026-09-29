"""
Stage 2 language distillation training entry point.

Loads frozen student from Stage 1 checkpoint, trains a separate language LLM
conditioned on the student's driving features.

Run:
    python -m simlingo_base_training.train_distill_language experiment=distill_language
"""

import os

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from lightning_fabric.plugins.environments import SLURMEnvironment
from lightning_utilities.core.rank_zero import rank_zero_only
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from pytorch_lightning.loggers import WandbLogger
from transformers import AutoProcessor

from simlingo_base_training.config import TrainConfig, register_configs
from simlingo_base_training.models.distill_language import LanguageDistillModel
from simlingo_base_training.utils.logging_project import setup_logging


class LocalSpawnSLURMEnvironment(SLURMEnvironment):
    """Spawn local GPU workers while retaining Lightning's Slurm requeue support."""

    def __init__(self):
        super().__init__()
        self._global_rank = 0
        self._world_size = 1

    @property
    def creates_processes_externally(self):
        return "LOCAL_RANK" in os.environ

    def world_size(self):
        return self._world_size

    def set_world_size(self, size):
        self._world_size = size

    def global_rank(self):
        return self._global_rank

    def set_global_rank(self, rank):
        self._global_rank = rank
        rank_zero_only.rank = rank

    def local_rank(self):
        return int(os.environ.get("LOCAL_RANK", 0))

    def node_rank(self):
        return int(os.environ.get("SLURM_NODEID", 0))


def should_enable_lr_monitor(loggers):
    return bool(loggers)


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)

    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"

    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"

    # ------------------------------------------------------------------
    # Teacher vision variant for DataModule processor
    # ------------------------------------------------------------------
    teacher_vision_variant = os.environ.get(
        "TEACHER_VISION_VARIANT", "OpenGVLab/InternVL2-1B"
    )
    print(f"[distill_lang] Teacher vision variant: {teacher_vision_variant}")

    processor = AutoProcessor.from_pretrained(teacher_vision_variant, trust_remote_code=True)

    # ------------------------------------------------------------------
    # DataModule (same as distill: teacher needs InternVL2 images + prompts)
    # ------------------------------------------------------------------
    data_module = hydra.utils.instantiate(
        cfg.data_module,
        processor=processor,
        encoder_variant=teacher_vision_variant,
        llm_variant=teacher_vision_variant,
        _recursive_=False,
    )

    # ------------------------------------------------------------------
    # LanguageDistillModel
    # ------------------------------------------------------------------
    model = hydra.utils.instantiate(cfg.model)

    print(OmegaConf.to_yaml(cfg))
    os.environ["WANDB_DISABLE_CODE"] = "True"

    # ------------------------------------------------------------------
    # Resume (only for Stage 2 itself, not Stage 1)
    # ------------------------------------------------------------------
    resume_path = cfg.resume_path
    resume_wandb = False
    if resume_path is None or not os.path.exists(resume_path):
        resume_wandb = True
    elif os.path.exists(resume_path) and cfg.resume:
        resume_wandb = True
    if resume_path is not None and os.path.exists(resume_path) and cfg.resume:
        pass
    else:
        resume_path = None

    # ------------------------------------------------------------------
    # Loggers
    # ------------------------------------------------------------------
    setup_logging(cfg)
    loggers = []
    if not cfg.debug and cfg.enable_wandb:
        wandblogger = WandbLogger(
            project=cfg.wandb_project,
            id=cfg.wandb_name,
            name=cfg.wandb_name,
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
            resume=resume_wandb,
        )
        wandblogger.watch(model)
        loggers.append(wandblogger)

    # ------------------------------------------------------------------
    # Strategy
    # ------------------------------------------------------------------
    strategy = cfg.strategy
    if strategy == "deepspeed_stage_2":
        cluster_environment = None
        if cfg.gpus > 1 and "SLURM_JOB_ID" in os.environ:
            cluster_environment = LocalSpawnSLURMEnvironment()
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2,
            loss_scale=cfg.fp16_loss_scale,
            logging_batch_size_per_gpu=cfg.data_module.batch_size,
            cluster_environment=cluster_environment,
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    checkpoint_args = dict(
        save_top_k=1,
        monitor=None,
        dirpath="./checkpoints",
        filename="{epoch:03d}",
        save_last=True,
    )
    if cfg.checkpoint_every_n_train_steps is None:
        checkpoint_args["every_n_epochs"] = cfg.val_every_n_epochs
    else:
        if cfg.checkpoint_every_n_train_steps < 1:
            raise ValueError("checkpoint_every_n_train_steps must be positive.")
        checkpoint_args["filename"] = "{epoch:03d}-{step:06d}"
        checkpoint_args["every_n_train_steps"] = cfg.checkpoint_every_n_train_steps
    checkpoint_callback = pl.callbacks.ModelCheckpoint(**checkpoint_args)
    callbacks = [checkpoint_callback, ModelSummary(max_depth=3)]
    # LearningRateMonitor requires at least one Trainer logger. Stage-2 runs
    # intentionally disable WandB on the cluster, so do not register the
    # callback when the logger list is empty.
    if should_enable_lr_monitor(loggers):
        callbacks.append(LearningRateMonitor(logging_interval="step"))

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = Trainer(
        accelerator="gpu",
        benchmark=True,
        callbacks=callbacks,
        devices=cfg.gpus,
        gradient_clip_val=1.0,
        log_every_n_steps=20,
        logger=loggers,
        precision=cfg.precision,
        strategy=strategy,
        sync_batchnorm=True,
        max_epochs=cfg.max_epochs,
        max_steps=cfg.max_steps,
        check_val_every_n_epoch=cfg.val_every_n_epochs,
    )

    trainer.fit(model, data_module, ckpt_path=resume_path)


if __name__ == "__main__":
    main()
