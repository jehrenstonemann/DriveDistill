"""Train the frozen nuScenes student driving-explanation head."""

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from pytorch_lightning.loggers import WandbLogger

from simlingo_base_training.config import TrainConfig
from simlingo_base_training.nuscenes.language import DrivingExplanationTokenizer
from simlingo_base_training.utils.logging_project import setup_logging


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    import math
    import os
    kl_weight = float(cfg.model.language_kl_weight)
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("language_kl_weight must be finite and non-negative")
    if kl_weight == 0 and os.environ.get("ALLOW_CE_ONLY") != "1":
        raise ValueError("Refusing KL=0 without explicit ALLOW_CE_ONLY=1")
    if kl_weight > 0 and (
        not cfg.data_module.language_teacher_cache_required
        or not cfg.data_module.language_teacher_cache_dir
    ):
        raise ValueError("KL requires a teacher logits cache with cache_required=true")
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)
    if cfg.debug:
        import os
        os.environ["WANDB_MODE"] = "offline"
    data_module = hydra.utils.instantiate(cfg.data_module)
    model = hydra.utils.instantiate(cfg.model)
    if os.environ.get("NUSCENES_LANGUAGE_INIT_CKPT"):
        # Warm-start the complete trained language head, unlike Stage-1 loading.
        initial = torch.load(os.environ["NUSCENES_LANGUAGE_INIT_CKPT"], map_location="cpu")
        model.load_state_dict(initial["state_dict"], strict=True)
    tokenizer = DrivingExplanationTokenizer(
        cfg.data_module.language_tokenizer_path,
        cfg.data_module.language_max_length,
    )
    if tokenizer.vocab_size != model.student.explanation_head.vocab_size:
        raise ValueError(
            f"tokenizer vocab={tokenizer.vocab_size} but language head vocab="
            f"{model.student.explanation_head.vocab_size}"
        )
    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"
    print(OmegaConf.to_yaml(cfg))
    setup_logging(cfg)
    loggers = []
    if not cfg.debug and cfg.enable_wandb:
        loggers.append(WandbLogger(
            project=cfg.wandb_project, name=cfg.wandb_name,
            id=cfg.wandb_name, config=OmegaConf.to_container(cfg, resolve=True),
        ))
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath="./checkpoints", filename="{epoch:03d}",
        monitor="val/language_loss", mode="min", save_top_k=3, save_last=True,
        every_n_epochs=cfg.checkpoint_every_n_epochs, auto_insert_metric_name=False,
    )
    callbacks = [checkpoint, ModelSummary(max_depth=3)]
    if not cfg.debug and cfg.enable_wandb:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = cfg.gpus if accelerator == "gpu" else 1
    strategy = cfg.strategy if devices != 1 else "auto"
    trainer = Trainer(
        accelerator=accelerator, devices=devices, strategy=strategy,
        precision=cfg.precision if accelerator == "gpu" else "32-true",
        callbacks=callbacks, logger=loggers, max_epochs=cfg.max_epochs,
        check_val_every_n_epoch=cfg.val_every_n_epochs,
        limit_train_batches=cfg.limit_train_batches,
        limit_val_batches=cfg.limit_val_batches,
        accumulate_grad_batches=cfg.accumulate_grad_batches,
        gradient_clip_val=1.0, log_every_n_steps=20,
    )
    resume = cfg.resume_path if cfg.resume and cfg.resume_path else None
    trainer.fit(model, data_module, ckpt_path=resume)


if __name__ == "__main__":
    main()
