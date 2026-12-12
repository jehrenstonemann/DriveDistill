from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union
import time

from hydra.core.config_store import ConfigStore

@dataclass
class CustomTimmEncoderConfig:
    variant: str = "vit_base_patch16_224"
    embed_dim: int = 512
    freeze: bool = False
    downsample_feature_grid_factor: Optional[int] = 2
    use_global_img: bool = False
    target_h: int = 12
    target_w: int = 24
    num_cameras: int = 1
    num_frames: int = 1

    _target_: str = "simlingo_base_training.models.encoder.custom_encoder.CustomTimmEncoderModel"

@dataclass
class OmniDriveDistillModelConfig:
    """Three-frame nuScenes student with fixed OmniDrive carrier semantics."""

    vision_model: Any
    student_ckpt: str = ""
    teacher_seed_path: str = ""
    allow_random_seeds: bool = False
    future_waypoints: int = 6
    carrier_hidden_size: int = 256
    carrier_layers: int = 2
    carrier_heads: int = 8
    carrier_feedforward: int = 1024
    planner_hidden_size: int = 512
    planner_layers: int = 4
    planner_heads: int = 8
    planner_feedforward: int = 2048
    depth_bins: int = 64
    gt_trajectory_weight: float = 1.0
    teacher_trajectory_weight: float = 1.0
    carrier_weight: float = 1.0
    state_weight: float = 1.0
    vision_weight: float = 1.0
    strict_teacher_targets: bool = True
    waypoint_ramp_fraction: float = 0.05
    lr: float = 3e-5
    vision_lr: float = 3e-5
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.999)
    pct_start: float = 0.05

    _target_: str = "simlingo_base_training.models.distill_omnidrive.OmniDriveDistillModel"

@dataclass
class NuScenesLanguageModelConfig:
    vision_model: Any
    stage1_ckpt: str = ""
    teacher_seed_path: str = ""
    allow_random_seeds: bool = False
    language_vocab_size: int = 32000
    language_hidden_size: int = 512
    language_layers: int = 6
    language_heads: int = 8
    language_feedforward: int = 2048
    language_scene_queries: int = 32
    language_max_length: int = 192
    future_waypoints: int = 6
    carrier_hidden_size: int = 256
    carrier_layers: int = 2
    carrier_heads: int = 8
    carrier_feedforward: int = 1024
    planner_hidden_size: int = 512
    planner_layers: int = 4
    planner_heads: int = 8
    planner_feedforward: int = 2048
    depth_bins: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    warmup_fraction: float = 0.05
    language_ce_weight: float = 1.0
    language_kl_weight: float = 0.1
    language_kl_temperature: float = 1.0
    language_kl_warmup_fraction: float = 0.1
    language_kl_total_epochs: int = 0
    language_kl_completed_epochs: int = 0

    _target_: str = "simlingo_base_training.models.distill_omnidrive.NuScenesLanguageModel"

@dataclass
class TrainConfig:
    model: Any
    data_module: Any

    seed: int = 42
    gpus: int = 8

    resume: bool = False
    resume_path: Optional[str] = None


    debug: bool = False
    overfit: int = 0
    submit: bool = True  # whether to checkpoint and submit the model during training
    fp16_loss_scale: float = 32.0 # 0.0 means dynamic loss scaling, only used with deepspeed

    output_root: str = "${hydra:runtime.cwd}"   # 默认 repo 根目录
    enable_wandb: bool = True
    wandb_project: Optional[str] = "drivedistill"
    if debug:
        wandb_name: Optional[str] = f"debug"
        gpus: int = 1
    else:
        # wandb_name: Optional[str] = f"debug"
        name: Optional[str] = "test"
        wandb_name: Optional[str] = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}"
    

    # max_steps: int = 100_000
    max_epochs: int = 20
    on_policy_epochs: int = 2
    precision: str = "16-mixed"
    strategy: str = "deepspeed_stage_2" # deepspeed_stage_2 ddp
    accumulate_grad_batches: int = 1
    devices: Union[str, int] = "auto"
    # val_check_interval: int = 5000
    val_every_n_epochs: int = 1
    checkpoint_every_n_epochs: int = 1
    checkpoint_save_top_k: int = 3
    limit_train_batches: Union[int, float] = 1.0
    limit_val_batches: Union[int, float] = 1.0

    checkpoint: Optional[str] = None
    weights: Optional[str] = None

def register_configs():
    cs = ConfigStore.instance()
    cs.store(name="train_base", node=TrainConfig)
    cs.store(group="model", name="distill_omnidrive", node=OmniDriveDistillModelConfig)
    cs.store(group="model", name="nuscenes_language", node=NuScenesLanguageModelConfig)
    cs.store(group="model/vision_model", name="custom_timm", node=CustomTimmEncoderConfig)


register_configs()
