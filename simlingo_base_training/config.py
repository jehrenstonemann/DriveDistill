from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import time

from hydra.core.config_store import ConfigStore

@dataclass
class LLaVAnextEncoderConfig:
    variant: str = "llava-hf/llava-v1.6-mistral-7b-hf"
    embed_dim: int = 512
    freeze: bool = False
    downsample_feature_grid_factor: Optional[int] = 2
    use_global_img: bool = False

    _target_: str = "simlingo_base_training.models.encoder.llavanext.LLaVAnextEncoderModel"

@dataclass
class ResnetEncoderConfig:
    variant: str = 'microsoft/resnet-34'
    embed_dim: int = 512
    freeze: bool = False
    downsample_feature_grid_factor: Optional[int] = 2
    use_global_img: bool = True

    _target_: str = "simlingo_base_training.models.encoder.resnet.ResnetEncoderModel"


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
class LanguageModelConfig:
    variant: str = "x-small"
    lora: bool = False
    _target_: str = "simlingo_base_training.models.language_model.llama.Llama"


@dataclass
class DrivingModelConfig:
    vision_model: Any
    language_model: Any

    lr: float = 1e-4
    vision_lr: Optional[float] = 1e-4

    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.999)
    pct_start: float = 0.05
    speed_wps_mode: str = '2d'
    predict_route_as_wps: bool = False
    speed_as_input: bool = True
    new_layer_norm_minmax: bool = False
    enable_language: bool = False
    route_as: str = 'target_point'

    _target_: str = "simlingo_base_training.models.driving.DrivingModel"


@dataclass
class DistillDrivingModelConfig(DrivingModelConfig):
    # Frozen teacher checkpoint path (simlingo_training model)
    teacher_ckpt: str = "/ocean/projects/cis260009p/huaz/project/simlingo/model/simlingo/checkpoints/epoch=013.ckpt"

    # Distillation loss weights
    distill_gt_w: float = 1.0        # ground-truth supervised MSE
    distill_vision_w: float = 0.5    # vision feature MSE
    distill_query_w: float = 0.5     # trainable-query output MSE
    distill_waypoint_w: float = 1.0  # waypoint prediction L1

    # Override defaults for distillation training
    lr: float = 3e-5
    vision_lr: float = 3e-5
    predict_route_as_wps: bool = True
    route_as: str = 'target_point'

    _target_: str = "simlingo_base_training.models.distill_driving.DistillDrivingModel"


@dataclass
class DistillLanguageModelConfig(DistillDrivingModelConfig):
    # Stage 1 checkpoint to load and freeze
    stage1_ckpt: str = ""  # path to Stage 1 .ckpt file or DeepSpeed dir

    # Separate language LLM for commentary generation
    lang_llm: Any = None  # instantiated via Hydra

    # Perceiver Resampler to compress vision tokens
    use_perceiver: bool = False
    perceiver_num_queries: int = 64
    perceiver_num_layers: int = 1

    # KL distillation (teacher-forcing, with GT text alignment)
    use_kl_distill: bool = False
    kl_temperature: float = 1.0
    kl_loss_weight: float = 1.0

    # On-policy KL distillation (student rollouts, no GT needed)
    on_policy_kl: bool = False
    on_policy_kl_temperature: float = 1.0
    on_policy_kl_weight: float = 1.0
    on_policy_max_new_tokens: int = 30

    # Override: Stage 2 does not need teacher model
    teacher_ckpt: str = ""

    # Stage 2 checkpoint to load lang_llm/proj/perceiver weights
    stage2_ckpt: str = ""

    # Override defaults for language-only training
    enable_language: bool = False  # student internal language disabled
    distill_gt_w: float = 0.0
    distill_vision_w: float = 0.0
    distill_query_w: float = 0.0
    distill_waypoint_w: float = 0.0

    _target_: str = "simlingo_base_training.models.distill_language.LanguageDistillModel"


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
    vision_weight: float = 0.0
    strict_teacher_targets: bool = False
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
    language_kl_weight: float = 0.0
    language_kl_temperature: float = 1.0
    language_kl_warmup_fraction: float = 0.1

    _target_: str = "simlingo_base_training.models.distill_omnidrive.NuScenesLanguageModel"


@dataclass
class DrivingDataModuleConfig:
    batch_size: int = 16
    num_workers: int = 10
    data_path: Any = "database/simlingo"
    bucket_path: str = "database/bucketsv2_simlingo"
    encoder: str = "llavanext" # "resnet"
    train_partitions: Optional[Dict[str, float]] = None
    cut_bottom_quarter: bool = False

    use_global_img: bool = False
    use_commentary: bool = False

    skip_first_n_frames: int = 10
    pred_len: int = 11 # including the current time step
    hist_len: int = 3 # including the current time step

    image_enhancing: bool = False
    img_augmentation: bool = True
    img_augmentation_prob: float = 0.5
    img_shift_augmentation: bool = True
    img_shift_augmentation_prob: float = 0.5 # 80% of the data that conains augmented views -> only a small portion of the dataset contains augmented views
    
    num_route_points: int = 20

    use_town13: bool = True
    use_old_towns: bool = True

    route_as: str = 'target_point' # coords, image, target_point
    _target_: str = "simlingo_base_training.dataloader.datamodule.DataModule"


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
    wandb_project: Optional[str] = "simlingo_base"
    if debug:
        wandb_name: Optional[str] = f"debug"
        gpus: int = 1
    else:
        # wandb_name: Optional[str] = f"debug"
        name: Optional[str] = "test"
        wandb_name: Optional[str] = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}"
    

    # max_steps: int = 100_000
    max_epochs: int = 20
    on_policy_epochs: int = 3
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
    weights: Optional[str] = None  # same as checkpoint, except we don't load optimizer


def register_configs():
    cs = ConfigStore.instance()
    cs.store(name="train_base", node=TrainConfig)
    cs.store(group="data_module", name="driving", node=DrivingDataModuleConfig)
    cs.store(group="model", name="driving", node=DrivingModelConfig)
    cs.store(group="model", name="distill", node=DistillDrivingModelConfig)
    cs.store(group="model", name="distill_lang", node=DistillLanguageModelConfig)
    cs.store(group="model", name="distill_omnidrive", node=OmniDriveDistillModelConfig)
    cs.store(group="model", name="nuscenes_language", node=NuScenesLanguageModelConfig)
    cs.store(group="model/vision_model", name="llavanext", node=LLaVAnextEncoderConfig)
    cs.store(group="model/vision_model", name="resnet", node=ResnetEncoderConfig)
    cs.store(group="model/vision_model", name="custom_timm", node=CustomTimmEncoderConfig)
    cs.store(group="model/language_model", name="llm", node=LanguageModelConfig)


register_configs()
