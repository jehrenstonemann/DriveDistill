"""
Knowledge distillation: frozen simlingo_training teacher → simlingo_base_training student.

Teacher forward pipeline (requires simlingo_training DrivingExample):
  1. LanguageAdaptor:  text prompt → token embeddings  (contains <IMG_CONTEXT> & <TARGET_POINT>)
  2. DrivingAdaptor:   trainable query tokens appended
  3. replace_placeholder_tokens:
       <IMG_CONTEXT>   → InternVL2 visual embeddings extracted from preprocessed patches
       <TARGET_POINT>  → wp_encoder(target_point coords)
  4. LLM forward on the full sequence
  5. Split → (adaptor_features, adaptor_logits)

Student forward pipeline (simlingo_base_training DrivingModel):
  • camera_images from DrivingLabel.image_ff_cropped  (cropped rgb, same as DatasetOutput.image_ff, no InternVL2 preprocess)
  • vehicle_speed + target_point from the same batch
  • ViT → language_projection → concat with speed/route → LLM → adaptor_features

Data used during distillation training:  simlingo_training DataModule
  Teacher uses InternVL2 patches in DrivingInput.camera_images; student uses raw cropped image_ff from the label.

Loss = distill_gt_w      * L_gt          (student wps vs ground-truth,    MSE)
     + distill_vision_w  * L_vision      (student vis-embeds vs teacher's VLM vis-embeds, MSE)
     + distill_query_w   * L_query       (student adaptor feats vs teacher's,  MSE)
     + distill_waypoint_w * L_waypoint   (student wps-pred vs teacher's,   L1 )
"""

from typing import Dict, Optional, Tuple
import time

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor, nn
from deepspeed.ops.adam import FusedAdam

# simlingo_training types (teacher data format)
from simlingo_training.utils.custom_types import (
    DrivingExample as TeacherDrivingExample,
    DrivingInput  as TeacherDrivingInput,
)
from simlingo_training.models.driving import DrivingModel as TeacherDrivingModel

# simlingo_base_training types (student)
from simlingo_base_training.models.driving import DrivingModel as StudentDrivingModel
from simlingo_base_training.models.mistake_centered import (
    mistake_centered_waypoint_loss,
    per_sample_waypoint_l1,
    project_to_relative_l2_trust_region_,
    teacher_correction_required,
)
from simlingo_base_training.models.utils import configure_params_groups, summarise_losses
from simlingo_base_training.utils.custom_types import (
    DrivingInput  as StudentDrivingInput,
    DrivingLabel  as StudentDrivingLabel,
    DrivingExample as StudentDrivingExample,
    ParamGroup, TrainingOutput,
)


def _seq_pool(x: Tensor, target_len: int) -> Tensor:
    """Align token-sequence length via adaptive average pooling.  [B, T, D] → [B, T', D]"""
    if x.size(1) == target_len:
        return x
    return F.adaptive_avg_pool1d(x.transpose(1, 2), target_len).transpose(1, 2)


class DistillDrivingModel(pl.LightningModule):
    """
    Lightning module that trains a simlingo_base student with knowledge
    distillation from a frozen simlingo_training teacher.

    Expected data:  simlingo_training.DrivingExample  (produced by simlingo_training DataModule)
    Student model:  simlingo_base_training.DrivingModel  (instantiated from Hydra config)
    """

    def __init__(
        self,
        # ---- student hyper-parameters (passed straight to DrivingModel) ----
        vision_model: nn.Module,
        language_model: nn.Module,
        lr: float = 3e-5,
        vision_lr: float = 3e-5,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.999),
        pct_start: float = 0.05,
        scheduler_total_steps: Optional[int] = None,
        speed_wps_mode: str = "2d",
        predict_route_as_wps: bool = True,
        speed_as_input: bool = True,
        new_layer_norm_minmax: bool = False,
        route_as: str = "target_point",
        # ---- teacher ----
        teacher_ckpt: str = "",
        # ---- distillation loss weights ----
        distill_gt_w: float = 1.0,
        distill_vision_w: float = 0.5,
        distill_query_w: float = 0.5,
        distill_waypoint_w: float = 1.0,
        distill_waypoint_on_policy_only: bool = False,
        distill_waypoint_error_scale: float = 0.0,
        distill_waypoint_error_normalizer: float = 1.0,
        distill_waypoint_max_weight: float = 4.0,
        distill_waypoint_mistake_threshold: float = 0.0,
        distill_waypoint_normalize_by_batch: bool = False,
        teacher_native_inference: bool = False,
        teacher_prompt_inference: bool = True,
        freeze_student_backbone: bool = False,
        train_student_waypoint_head_only: bool = False,
        max_relative_head_drift: float = 0.0,
        # ---- misc ----
        variant: Optional[str] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["vision_model", "language_model"])

        # ------------------------------------------------------------------ #
        # Student model
        # ------------------------------------------------------------------ #
        self.student = StudentDrivingModel(
            vision_model=vision_model,
            language_model=language_model,
            lr=lr,
            vision_lr=vision_lr,
            weight_decay=weight_decay,
            betas=betas,
            pct_start=pct_start,
            speed_wps_mode=speed_wps_mode,
            predict_route_as_wps=predict_route_as_wps,
            speed_as_input=speed_as_input,
            new_layer_norm_minmax=new_layer_norm_minmax,
            route_as=route_as,
        )
        if freeze_student_backbone:
            for module in (self.student.vision_model, self.student.language_model):
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if train_student_waypoint_head_only:
            for parameter in self.student.parameters():
                parameter.requires_grad = False
            for parameter in self.student.adaptors.driving.parameters():
                parameter.requires_grad = True

        # ------------------------------------------------------------------ #
        # Teacher model (frozen)
        # ------------------------------------------------------------------ #
        assert teacher_ckpt, "teacher_ckpt must be provided"
        teacher = self._load_teacher(teacher_ckpt)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        self.teacher = teacher

        # ------------------------------------------------------------------ #
        # Feature-alignment projections  (student dim → teacher dim)
        # ------------------------------------------------------------------ #
        s_llm = self.student.language_model.hidden_size
        t_llm = self.teacher.language_model.hidden_size

        # Teacher visual dim: extract_feature() goes through mlp1 whose final
        # Linear maps to llm hidden_size.  Fall back to t_llm if not accessible.
        try:
            t_vis_dim = self.teacher.vision_model.image_encoder.model.mlp1[-1].out_features
        except Exception:
            t_vis_dim = t_llm

        s_vis_dim = self.student.vision_model.token_size  # after student language_projection

        # Initialised eagerly so configure_optimizers can register them in the optimizer.
        self.vis_proj: nn.Module = (
            nn.Linear(s_vis_dim, t_vis_dim, bias=False) if s_vis_dim != t_vis_dim else nn.Identity()
        )

        self.query_proj: nn.Module = (
            nn.Linear(s_llm, t_llm, bias=False) if s_llm != t_llm else nn.Identity()
        )
        if train_student_waypoint_head_only:
            for module in (self.vis_proj, self.query_proj):
                for parameter in module.parameters():
                    parameter.requires_grad = False

        # ------------------------------------------------------------------ #
        # Loss weights & hyper-parameters
        # ------------------------------------------------------------------ #
        self.distill_gt_w       = distill_gt_w
        self.distill_vision_w   = distill_vision_w
        self.distill_query_w    = distill_query_w
        self.distill_waypoint_w = distill_waypoint_w
        self.distill_waypoint_on_policy_only = distill_waypoint_on_policy_only
        self.distill_waypoint_error_scale = distill_waypoint_error_scale
        self.distill_waypoint_error_normalizer = distill_waypoint_error_normalizer
        self.distill_waypoint_max_weight = distill_waypoint_max_weight
        self.distill_waypoint_mistake_threshold = distill_waypoint_mistake_threshold
        self.distill_waypoint_normalize_by_batch = distill_waypoint_normalize_by_batch
        self.teacher_native_inference = teacher_native_inference
        self.teacher_prompt_inference = teacher_prompt_inference
        self.max_relative_head_drift = max_relative_head_drift
        self._head_anchors: Dict[str, Tensor] = {}

        if self.teacher_native_inference and (self.distill_vision_w > 0 or self.distill_query_w > 0):
            raise ValueError(
                "Native teacher inference is only compatible with waypoint-only distillation."
            )
        if self.max_relative_head_drift < 0:
            raise ValueError("max_relative_head_drift must be non-negative.")

        self.lr          = lr
        self.vision_lr   = vision_lr
        self.weight_decay = weight_decay
        self.betas       = betas
        self.pct_start   = pct_start
        self.scheduler_total_steps = scheduler_total_steps

    # ------------------------------------------------------------------ #
    # Teacher loading
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_teacher(ckpt_path: str) -> TeacherDrivingModel:
        import os
        import hydra
        from omegaconf import OmegaConf
        from transformers import AutoProcessor

        # ---- DeepSpeed ZeRO directory checkpoint ----
        if os.path.isdir(ckpt_path):
            pytorch_model_pt = os.path.join(ckpt_path, "pytorch_model.pt")
            if os.path.exists(pytorch_model_pt):
                state_dict = torch.load(pytorch_model_pt, map_location="cpu")
            else:
                from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
                state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)

            # Strip potential "module." prefix added by DeepSpeed
            if any(k.startswith("module.") for k in state_dict):
                state_dict = {k[len("module."):]: v for k, v in state_dict.items()}

            # Locate .hydra/config.yaml two levels up:
            #   <run_dir>/checkpoints/epoch=NNN.ckpt  →  <run_dir>/.hydra/config.yaml
            run_dir = os.path.dirname(os.path.dirname(ckpt_path))
            hydra_cfg_path = os.path.join(run_dir, ".hydra", "config.yaml")
            if not os.path.exists(hydra_cfg_path):
                raise FileNotFoundError(
                    f"[distill] Cannot find teacher config at {hydra_cfg_path}."
                )

            cfg = OmegaConf.load(hydra_cfg_path)

            # simlingo_training.DrivingModel needs processor, cfg_data_module, cache_dir
            vision_variant = cfg.model.vision_model.variant
            processor = AutoProcessor.from_pretrained(vision_variant, trust_remote_code=True)

            # Add the same special tokens that simlingo_training DataModule adds.
            # This MUST happen before instantiating the teacher so that:
            #   1. additional_special_tokens_ids[0] points to <WAYPOINTS> (above <IMG_CONTEXT>),
            #      preventing replace_placeholder_tokens from treating <IMG_CONTEXT> as a
            #      coordinate placeholder (which would cause a KeyError).
            #   2. LLM.resize_token_embeddings (if called) matches the saved state dict.
            _DM_SPECIAL_TOKENS = [
                '<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>', '<ORG_WAYPOINTS>',
                '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>', '<TARGET_POINT>',
            ]
            _tok = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
            _tok.add_special_tokens({'additional_special_tokens': _DM_SPECIAL_TOKENS})
            _tok.padding_side = "left"

            teacher: TeacherDrivingModel = hydra.utils.instantiate(
                cfg.model,
                cfg_data_module=cfg.data_module,
                processor=processor,
                cache_dir=None,
                _recursive_=False,
            )
            missing, unexpected = teacher.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"[distill] Teacher missing keys ({len(missing)}): {missing[:5]} …")
            print(f"\033[92m[distill] Teacher loaded from DeepSpeed dir: {ckpt_path}\033[0m")
            return teacher

        # ---- Regular PL .ckpt file ----
        try:
            teacher = TeacherDrivingModel.load_from_checkpoint(
                ckpt_path, map_location="cpu", strict=False
            )
            print(f"\033[92m[distill] Teacher loaded via load_from_checkpoint: {ckpt_path}\033[0m")
            return teacher
        except Exception as e:
            print(f"[distill] load_from_checkpoint failed ({e}), trying raw state_dict …")

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        hp = ckpt.get("hyper_parameters", {})
        teacher = TeacherDrivingModel(**hp)
        teacher.load_state_dict(state_dict, strict=False)
        print(f"\033[92m[distill] Teacher loaded via state_dict: {ckpt_path}\033[0m")
        return teacher

    # ------------------------------------------------------------------ #
    # Build student DrivingInput / DrivingLabel from teacher batch
    # ------------------------------------------------------------------ #

    def _make_student_input(
        self, teacher_batch: TeacherDrivingExample
    ) -> Tuple[StudentDrivingInput, StudentDrivingLabel]:
        """Convert a simlingo_training DrivingExample into a base_training DrivingInput+Label.

        camera_images : image_ff_cropped  [B, T, C, H, W]  (cropped rgb, not InternVL2 patches)
        vehicle_speed : [B]  → unsqueeze to [B, 1]
        target_point  : [B, N_tp, 2]  used as map_route for WaypointInputAdaptor
        waypoints     : [B, F, 2]  teacher labels (first 10 steps used for student)
        path          : [B, 20, 2] route used as route_adjusted for student
        """
        d_in  = teacher_batch.driving_input
        d_lbl = teacher_batch.driving_label

        B = d_in.camera_images.size(0)

        # ---- Images: cropped image_ff only (no preprocess_image_batch) ----
        raw = d_lbl.image_ff_cropped
        if raw is None:
            raise RuntimeError(
                "distillation expects DrivingLabel.image_ff_cropped; use an up-to-date simlingo_training DataModule."
            )
        imgs = raw.float()
        if imgs.dim() == 4:
            imgs = imgs.unsqueeze(1)
        imgs = imgs.unsqueeze(2)

        # ---- Speed ----
        speed = d_in.vehicle_speed                 # [B] or [B, 1]
        if speed.dim() == 1:
            speed = speed.unsqueeze(-1)            # [B, 1]

        # ---- Route / target_point ----
        # target_point: [B, N_tp, 2]  or [B, 2]
        tgt = d_in.target_point
        if tgt.dim() == 2:
            tgt = tgt.unsqueeze(1)                 # [B, 1, 2]

        # ---- Camera intrinsics / extrinsics ----
        # Reuse teacher's (shapes differ: teacher is [B, 3, 3] not [B, N, 3, 3])
        intrinsics = d_in.camera_intrinsics
        if intrinsics.dim() == 3:                  # [B, 3, 3] → [B, 1, 3, 3]
            intrinsics = intrinsics.unsqueeze(1)
        extrinsics = d_in.camera_extrinsics
        if extrinsics.dim() == 3:
            extrinsics = extrinsics.unsqueeze(1)

        student_input = StudentDrivingInput(
            camera_images    = imgs,
            image_sizes      = None,
            camera_intrinsics= intrinsics,
            camera_extrinsics= extrinsics,
            vehicle_speed    = speed,
            map_route        = tgt,          # WaypointInputAdaptor: [B, N, 2]
            target_point     = d_in.target_point if d_in.target_point.dim() == 2
                               else d_in.target_point[:, 0],   # [B, 2]
        )

        # ---- Labels ----
        # Teacher: waypoints [B, F, 2]  (F may be 11, student uses 10)
        # Teacher: path      [B, 20, 2] (route waypoints)
        wps   = d_lbl.waypoints
        route = d_lbl.path
        F_s   = self.student.adaptors.driving.future_speed_waypoints  # typically 10

        # Student GT waypoints (first F_s steps)
        wps_student = wps[:, :F_s]

        # Student time-delta (dummy, [B, F_s])
        time_delta = torch.zeros(B, F_s, device=wps.device)

        # waypoints_1d (cumulative distance, [B, F_s-1, 2])
        diffs = wps_student[:, 1:] - wps_student[:, :-1]
        dists = diffs.norm(dim=-1, keepdim=True)
        wps_1d = torch.cat([torch.zeros(B, 1, 1, device=wps.device), dists.cumsum(1)], dim=1)
        wps_1d = torch.cat([wps_1d, torch.zeros_like(wps_1d)], dim=-1)  # [B, F_s, 2]

        student_label = StudentDrivingLabel(
            time_delta_sec = time_delta,
            waypoints      = wps_student,
            waypoints_1d   = wps_1d,
            route_adjusted = route[:, :20],          # [B, 20, 2]
        )

        student_example = StudentDrivingExample(
            driving_input = student_input,
            driving_label = student_label,
            run_id        = teacher_batch.run_id,
            timestamp     = torch.zeros(B, dtype=torch.int64, device=wps.device),
        )

        return student_example

    # ------------------------------------------------------------------ #
    # Teacher: get vision features (before LLM) for distillation
    # ------------------------------------------------------------------ #

    def _teacher_vis_embeds(self, teacher_batch: TeacherDrivingExample) -> Optional[Tensor]:
        """Extract InternVL2 visual features standalone (kept for reference / offline use).
        Returns [B*NP, tokens_per_patch, D_vis].
        During training, vis features are obtained for free from forward_model_with_vis().
        """
        pixel_values = teacher_batch.driving_input.camera_images  # [B, T, N_patches, C, H, W]
        B, T, N_patches, C, H, W = pixel_values.shape
        flat = pixel_values.view(B * T * N_patches, C, H, W)
        return self.teacher.vision_model.image_encoder.model.extract_feature(flat)
        

    # ------------------------------------------------------------------ #
    # Main loss computation
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Timing helpers
    # ------------------------------------------------------------------ #
    _timing_step: int = 0
    _TIMING_INTERVAL: int = 50   # print timing every N steps
    _TIMING_WARMUP: int = 5      # skip first N steps (GPU warm-up)

    def _sync(self) -> float:
        """GPU sync + wall-clock timestamp (seconds)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def forward_loss(self, teacher_batch: TeacherDrivingExample) -> TrainingOutput:
        """
        1. Teacher forward  (frozen)  — full pipeline with prompts
        2. Student forward            — image_ff_cropped + speed + target_point
        3. Compute 4 distillation losses
        """
        do_timing = (
            DistillDrivingModel._timing_step >= self._TIMING_WARMUP
            and DistillDrivingModel._timing_step % self._TIMING_INTERVAL == 0
        )
        DistillDrivingModel._timing_step += 1

        if do_timing:
            t0 = self._sync()

        is_on_policy = getattr(teacher_batch.driving_label, "is_on_policy", None)
        teacher_required = (
            self.distill_vision_w > 0
            or self.distill_query_w > 0
            or teacher_correction_required(
                self.distill_waypoint_w,
                self.distill_waypoint_on_policy_only,
                is_on_policy,
            )
        )

        # ---------------------------------------------------------------- #
        # 1. TEACHER (frozen)
        # ---------------------------------------------------------------- #
        with torch.no_grad():
            if not teacher_required:
                t_preds = {}
                t_driving_feats = None
                t_vis = None
                if do_timing:
                    t1_adaptor = t2_llm = t3_split = t4_vis = self._sync()
            elif self.teacher_native_inference:
                t_speed_wps, t_route, _ = self.teacher(teacher_batch)
                t_preds = {"speed_wps": t_speed_wps, "route": t_route}
                t_driving_feats = None
                t_vis = None
                if do_timing:
                    t1_adaptor = t2_llm = t3_split = t4_vis = self._sync()
            else:
            # Teacher full adaptor outputs — inference=True → uses prompt_inference (question only,
            # no CoT answer text), so waypoint predictions are NOT conditioned on the answer.
                t_adaptor_dict = self.teacher.adaptors(
                    teacher_batch, inference=self.teacher_prompt_inference
                )

                if do_timing:
                    t1_adaptor = self._sync()

            # Single pass: LLM forward + VLM vis-features captured inside replace_placeholder_tokens_with_vis
                t_adaptor_feats, _t_adaptor_logits, t_vis = self.teacher.forward_model_with_vis(
                    teacher_batch.driving_input, t_adaptor_dict
                )  # [B, Q_all, D_t], [B*NP, tokens, D_vis] or None

                if do_timing:
                    t2_llm = self._sync()

            # Split by adaptor — mirror teacher's own inference path
                t_by_adaptor = self.teacher.adaptors.split_outputs_by_adaptor(
                    t_adaptor_dict, t_adaptor_feats
                )
                t_driving_feats = t_by_adaptor["driving"]  # [B, Q_driving, D_t]

            # Teacher waypoint predictions (driving features only, no logits needed)
                t_preds = self.teacher.adaptors.driving.get_predictions(t_driving_feats)

                if do_timing:
                    t3_split = self._sync()

                if do_timing:
                    t4_vis = self._sync()  # no separate VLM pass; t3==t4 confirms the saving

        # ---------------------------------------------------------------- #
        # 2. STUDENT
        # ---------------------------------------------------------------- #
        student_example = self._make_student_input(teacher_batch)

        if do_timing:
            t5_make_input = self._sync()

        # Raw student vision embeddings (before speed/route concat)
        s_img = student_example.driving_input.camera_images
        s_vis_raw, _ = self.student.vision_model.forward(s_img, image_sizes=None)
        s_vis = self.student.language_projection(s_vis_raw)    # [B, V_s, D_s]

        if do_timing:
            t6_s_vis = self._sync()

        # Full student forward: vision + speed + route → LLM → adaptor outputs
        s_adaptor_dict = self.student.adaptors(student_example)
        s_adaptor_embeds = s_adaptor_dict["inputs"]
        s_adaptor_feats = self.student.forward_model(
            student_example.driving_input, s_adaptor_embeds,vis_emb=s_vis
        )  # [B, Q_s, D_s]

        if do_timing:
            t7_s_llm = self._sync()

        # Student GT loss
        gt_loss_dict = self.student.adaptors.compute_loss(
            s_adaptor_feats, s_adaptor_dict, student_example
        )
        gt_losses_only = {k: v for k, v in gt_loss_dict.items() if k.endswith("loss")}
        if is_on_policy is not None:
            offline_mask = ~is_on_policy.bool()
            for key, (values, counts) in gt_losses_only.items():
                mask = offline_mask
                while mask.ndim < values.ndim:
                    mask = mask.unsqueeze(-1)
                gt_losses_only[key] = (values * mask, counts * mask)
        gt_summary = summarise_losses(gt_losses_only)

        if do_timing:
            t8_gt_loss = self._sync()

        # ---------------------------------------------------------------- #
        # 3. DISTILLATION LOSSES
        # ---------------------------------------------------------------- #
        device = s_vis.device
        # Use the student LLM's compute dtype as the common dtype for all losses.
        # This avoids float/half mismatches when DeepSpeed casts parameters to fp16.
        _dtype = next(self.student.language_model.parameters()).dtype

        # --- Vision feature distillation ---
        vis_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        if t_vis is not None and self.distill_vision_w > 0:
            # Flatten teacher vis: [B*T*N_patches, tokens, D_vis] → [B, tokens, D_vis]
            B_img = student_example.driving_input.camera_images.size(0)
            t_vis_b = t_vis.view(B_img, -1, t_vis.size(-1)).to(_dtype)
            s_vis_proj = self.vis_proj(s_vis.to(_dtype))                    # [B, V_s, D_t]
            t_vis_aligned = _seq_pool(t_vis_b.detach(), s_vis_proj.size(1)) # [B, V_s, D_t]
            vis_loss = F.mse_loss(s_vis_proj, t_vis_aligned)

        # --- Query feature distillation ---
        query_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        if self.distill_query_w > 0:
            assert t_driving_feats is not None
            s_q_proj = self.query_proj(s_adaptor_feats.to(_dtype))          # [B, Q_s, D_t]
            t_q_aligned = _seq_pool(
                t_driving_feats.detach().to(_dtype), s_q_proj.size(1)
            )
            query_loss = F.mse_loss(s_q_proj, t_q_aligned)

        # --- Waypoint prediction distillation ---
        waypoint_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        waypoint_mistake_fraction = torch.tensor(0.0, device=device, dtype=_dtype)
        waypoint_head_metrics: Dict[str, Tensor] = {
            "distill_speed_wps": waypoint_loss.detach(),
            "distill_speed_wps_mistake_fraction": waypoint_mistake_fraction.detach(),
            "distill_route": waypoint_loss.detach(),
            "distill_route_mistake_fraction": waypoint_mistake_fraction.detach(),
        }
        if self.distill_waypoint_w > 0:
            s_preds = self.student.adaptors.driving.get_predictions(s_adaptor_feats)
            head_losses = []
            head_acceptance = []
            for key in ("speed_wps", "route"):
                if key in s_preds and key in t_preds:
                    s_p = s_preds[key].to(_dtype)
                    t_p = t_preds[key].detach().to(_dtype)
                    waypoint_error = per_sample_waypoint_l1(s_p, t_p, key)
                    correction_mask = (
                        is_on_policy if self.distill_waypoint_on_policy_only else None
                    )
                    correction = mistake_centered_waypoint_loss(
                        waypoint_error=waypoint_error,
                        is_on_policy=correction_mask,
                        mistake_threshold=self.distill_waypoint_mistake_threshold,
                        normalize_by_batch=self.distill_waypoint_normalize_by_batch,
                        error_scale=self.distill_waypoint_error_scale,
                        error_normalizer=self.distill_waypoint_error_normalizer,
                        max_weight=self.distill_waypoint_max_weight,
                    )
                    acceptance = correction.accepted.to(_dtype).mean()
                    head_losses.append(correction.loss)
                    head_acceptance.append(acceptance)
                    waypoint_head_metrics[f"distill_{key}"] = correction.loss.detach()
                    waypoint_head_metrics[f"distill_{key}_mistake_fraction"] = acceptance.detach()
            if head_losses:
                waypoint_loss = torch.stack(head_losses).mean()
                waypoint_mistake_fraction = torch.stack(head_acceptance).mean()

        if do_timing:
            t9_distill = self._sync()
            rank = getattr(self, "global_rank", 0)
            if rank == 0:
                def _ms(a, b): return f"{(b - a) * 1000:.1f} ms"
                total_ms = (t9_distill - t0) * 1000
                print(
                    f"\n\033[96m[TIMING] step={DistillDrivingModel._timing_step - 1}  "
                    f"total={total_ms:.1f} ms\033[0m\n"
                    f"  Teacher adaptors  (text→embed):  {_ms(t0,       t1_adaptor)}\n"
                    f"  Teacher LLM+VLM (one pass):      {_ms(t1_adaptor, t2_llm)}\n"
                    f"  Teacher split+wp predict:        {_ms(t2_llm,    t3_split)}\n"
                    f"  Teacher VLM extra pass (=0 ok):  {_ms(t3_split,  t4_vis)}\n"
                    f"  _make_student_input:             {_ms(t4_vis,    t5_make_input)}\n"
                    f"  Student ViT + lang_proj:         {_ms(t5_make_input, t6_s_vis)}\n"
                    f"  Student adaptors + LLM fwd:      {_ms(t6_s_vis,  t7_s_llm)}\n"
                    f"  Student GT loss:                 {_ms(t7_s_llm,  t8_gt_loss)}\n"
                    f"  Distillation losses:             {_ms(t8_gt_loss, t9_distill)}\n"
                    , flush=True
                )

        # ---------------------------------------------------------------- #
        # 4. WEIGHTED TOTAL
        # ---------------------------------------------------------------- #
        total_loss = (
            self.distill_gt_w       * gt_summary.loss
            + self.distill_vision_w   * vis_loss
            + self.distill_query_w    * query_loss
            + self.distill_waypoint_w * waypoint_loss
        )

        # Build combined loss dict for logging
        ones = lambda v: torch.ones(1, dtype=torch.long, device=v.device)
        combined = {
            **gt_losses_only,
            "distill_vision_loss":   (vis_loss.unsqueeze(0),    ones(vis_loss)),
            "distill_query_loss":    (query_loss.unsqueeze(0),  ones(query_loss)),
            "distill_waypoint_loss": (waypoint_loss.unsqueeze(0), ones(waypoint_loss)),
        }
        base_summary = summarise_losses(combined)
        return TrainingOutput(
            loss=total_loss,
            loss_values=base_summary.loss_values,
            loss_counts=base_summary.loss_counts,
            loss_averages={
                **base_summary.loss_averages,
                "distill_gt":       gt_summary.loss.detach(),
                "distill_vision":   vis_loss.detach(),
                "distill_query":    query_loss.detach(),
                "distill_waypoint": waypoint_loss.detach(),
                "distill_waypoint_mistake_fraction": waypoint_mistake_fraction.detach(),
                "distill_teacher_batch_fraction": waypoint_loss.new_tensor(
                    float(teacher_required)
                ),
                **waypoint_head_metrics,
            },
        )

    # ------------------------------------------------------------------ #
    # Lightning hooks
    # ------------------------------------------------------------------ #

    def training_step(self, batch: TeacherDrivingExample, _batch_idx: int = 0):
        output = self.forward_loss(batch)
        self._log_output(output, "train")
        self.log("train/loss", output.loss, on_step=True, on_epoch=True, prog_bar=True)
        if self._head_anchors:
            self.log("train/head_relative_drift", self._head_relative_drift(), on_step=True)
        return {"loss": output.loss}

    def on_train_start(self) -> None:
        self._head_anchors = {
            name: parameter.detach().clone()
            for name, parameter in self.student.adaptors.driving.named_parameters()
            if parameter.requires_grad
        }

    def on_train_batch_end(self, _outputs, _batch, _batch_idx: int) -> None:
        if self.max_relative_head_drift <= 0 or not self._head_anchors:
            return
        with torch.no_grad():
            for name, parameter in self.student.adaptors.driving.named_parameters():
                anchor = self._head_anchors.get(name)
                if anchor is None:
                    continue
                project_to_relative_l2_trust_region_(
                    parameter,
                    anchor,
                    self.max_relative_head_drift,
                )

    def _head_relative_drift(self) -> Tensor:
        relative_drifts = []
        for name, parameter in self.student.adaptors.driving.named_parameters():
            anchor = self._head_anchors.get(name)
            if anchor is not None:
                relative_drifts.append(
                    (parameter - anchor).norm() / anchor.norm().clamp_min(1e-6)
                )
        if not relative_drifts:
            return next(self.parameters()).new_zeros(())
        return torch.stack(relative_drifts).max()

    def validation_step(self, batch: TeacherDrivingExample, _batch_idx: int = 0):
        output = self.forward_loss(batch)
        self._log_output(output, "val")
        self.log("val/loss", output.loss, on_step=False, on_epoch=True, prog_bar=True)
        return {"loss": output.loss}

    def _log_output(self, output: TrainingOutput, mode: str):
        losses = {k: v.detach() for k, v in output.loss_averages.items()}
        counts = {k: v.detach().sum() for k, v in output.loss_counts.items()}
        losses["loss"] = output.loss.detach()
        counts["loss"] = 1
        for k, v in sorted(losses.items()):
            self.log(f"{mode}_losses/{k}", v,
                     batch_size=counts.get(k, 1), sync_dist=True, add_dataloader_idx=False)

    # ------------------------------------------------------------------ #
    # Optimizer: only student params, teacher is frozen
    # ------------------------------------------------------------------ #

    def configure_optimizers(self):
        # Build param groups for the student (not for teacher)
        param_groups = [
            ParamGroup(
                r"^student\.(language_model|language_projection|adaptors|speed_encoder|route_encoder)\..*",
                self.lr, self.weight_decay,
            ),
            ParamGroup(r"^student\.vision_model\..*", self.vision_lr, self.weight_decay),
            ParamGroup(r"^(vis_proj|query_proj)\..*", self.lr, self.weight_decay),
        ]
        optimizer_class = (
            FusedAdam
            if isinstance(self.trainer.strategy, pl.strategies.DeepSpeedStrategy)
            else torch.optim.AdamW
        )
        optimizer = optimizer_class(
            configure_params_groups(self, param_groups, verbose=False),
            betas=self.betas,
        )
        lrs = [pg["lr"] for pg in optimizer.param_groups]
        max_steps = self.scheduler_total_steps
        if max_steps is None:
            max_steps = (
                self.trainer.estimated_stepping_batches
                if self.trainer.max_steps == -1
                else self.trainer.max_steps
            )
        if max_steps < 1 or (self.trainer.max_steps != -1 and max_steps < self.trainer.max_steps):
            raise ValueError("scheduler_total_steps must cover every requested optimizer step.")
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lrs, total_steps=max_steps, pct_start=self.pct_start
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "frequency": 1, "interval": "step"},
        }
