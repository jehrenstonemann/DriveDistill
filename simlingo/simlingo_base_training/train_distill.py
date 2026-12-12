"""
Distillation training entry point.

Uses simlingo_training's DataModule (teacher needs full prompt + InternVL2 images).
Model: simlingo_base_training.models.distill_driving.DistillDrivingModel

Run:
    python -m simlingo_base_training.train_distill experiment=distill_custom_timm
"""

import os

import hydra
import pytorch_lightning as pl
import torch
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from pytorch_lightning.loggers import WandbLogger
from transformers import AutoProcessor

from simlingo_base_training.config import TrainConfig, register_configs
from simlingo_base_training.models.distill_driving import DistillDrivingModel
from simlingo_base_training.utils.logging_project import setup_logging


def _load_initial_weights(model, path):
    """Warm-start weights from Lightning, exported state dicts or DeepSpeed."""
    if os.path.isdir(path):
        state = get_fp32_state_dict_from_zero_checkpoint(path)
    else:
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state.get("module", state))
    state = {(key[len("module."):] if key.startswith("module.") else key): value for key, value in state.items()}
    if not set(state).intersection(model.state_dict()):
        raise ValueError("Initial checkpoint has no matching model parameters")
    return model.load_state_dict(state, strict=False)


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)

    if os.environ.get("SIMLINGO_ABLATION_REQUIRE_ALL_ONLY") == "1":
        partitions = dict(cfg.data_module.train_partitions)
        if partitions != {"all": 1.0}:
            raise ValueError(
                "Offline ablation requires only the all partition; "
                f"resolved train_partitions={partitions}"
            )

    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"

    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"

    # ------------------------------------------------------------------
    # Teacher encoder variant determines the DataModule processor
    # ------------------------------------------------------------------
    # The teacher ckpt stores hyper_parameters; we need its vision variant
    # to initialise the simlingo_training DataModule correctly.
    # Fall back to InternVL2-1B if not inferrable.
    teacher_ckpt = cfg.model.teacher_ckpt
    try:
        ckpt_hp = torch.load(teacher_ckpt, map_location="cpu").get("hyper_parameters", {})
        teacher_vision_variant = ckpt_hp.get("vision_model", {}).get("variant", "OpenGVLab/InternVL2-1B")
    except Exception:
        teacher_vision_variant = "OpenGVLab/InternVL2-1B"
    print(f"[distill] Teacher vision variant: {teacher_vision_variant}")

    processor = AutoProcessor.from_pretrained(teacher_vision_variant, trust_remote_code=True)

    # ------------------------------------------------------------------
    # simlingo_training DataModule  (teacher needs prompt + InternVL2 images)
    # ------------------------------------------------------------------
    data_module = hydra.utils.instantiate(
        cfg.data_module,
        processor=processor,
        encoder_variant=teacher_vision_variant,
        llm_variant=teacher_vision_variant,   # tokenizer for LanguageAdaptor
        _recursive_=False,
    )

    # ------------------------------------------------------------------
    # Distillation model
    # _recursive_=True (default): vision_model and language_model are
    # instantiated as real nn.Module objects before being passed to
    # DistillDrivingModel.__init__, so language_model.hidden_size works.
    # ------------------------------------------------------------------
    model = hydra.utils.instantiate(cfg.model)

    if cfg.checkpoint is not None:
        _load_initial_weights(model, cfg.checkpoint)

    print(OmegaConf.to_yaml(cfg))
    os.environ["WANDB_DISABLE_CODE"] = "True"

    # ------------------------------------------------------------------
    # Resume logic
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
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2,
            loss_scale=cfg.fp16_loss_scale,
            logging_batch_size_per_gpu=cfg.data_module.batch_size,
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    checkpoint_args = dict(
        save_top_k=-1,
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
    # Lightning disables loggers in fast_dev_run, and offline ablations may
    # explicitly disable WandB. LearningRateMonitor needs an active logger.
    if not cfg.debug and not cfg.fast_dev_run and loggers:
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
        fast_dev_run=cfg.fast_dev_run,
    )

    trainer.fit(model, data_module, ckpt_path=resume_path)


if __name__ == "__main__":
    main()
