"""
Stage 2 language distillation.

Loads a frozen student DrivingModel from a Stage 1 checkpoint, attaches a separate
language LLM, and trains only the language LLM (+ projection layers) to generate
commentary text conditioned on the student's driving features.

Architecture:
  Frozen Student (Stage 1 ckpt)              New Language LLM (trainable)
    ViT -> s_vis
    Speed enc ──┤
    Route enc ──┤──→ get_fixed_input_embeds ──→ vis_proj_to_lang ─┐
    Adaptor query → LLM → adaptor_feats ──────→ adp_proj_to_lang ─┤
                                                                    ├─→ [prefix, BOS, lang_tokens] → lang_llm → CE loss
"""

from typing import Dict, Optional, Tuple
import time

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor, nn
from deepspeed.ops.adam import FusedAdam

from simlingo_training.utils.custom_types import (
    DrivingExample as TeacherDrivingExample,
)

from simlingo_base_training.models.driving import DrivingModel as StudentDrivingModel
from simlingo_base_training.models.perceiver import PerceiverResampler
from simlingo_base_training.models.utils import configure_params_groups, summarise_losses
from simlingo_base_training.utils.custom_types import (
    DrivingInput  as StudentDrivingInput,
    DrivingLabel  as StudentDrivingLabel,
    DrivingExample as StudentDrivingExample,
    ParamGroup, TrainingOutput,
)


class LanguageDistillModel(pl.LightningModule):
    """Stage 2: frozen driving student + separate trainable language LLM."""

    def __init__(
        self,
        # ---- frozen student params (same as Stage 1) ----
        vision_model: nn.Module,
        language_model: nn.Module,
        lr: float = 3e-5,
        vision_lr: float = 3e-5,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.999),
        pct_start: float = 0.05,
        speed_wps_mode: str = "2d",
        predict_route_as_wps: bool = True,
        speed_as_input: bool = True,
        new_layer_norm_minmax: bool = False,
        route_as: str = "target_point",
        enable_language: bool = False,
        # ---- Stage 1 checkpoint ----
        stage1_ckpt: str = "",
        # ---- new language LLM ----
        lang_llm: nn.Module = None,
        # ---- teacher (unused in Stage 2, accepted for config compat) ----
        teacher_ckpt: str = "",
        # ---- perceiver ----
        use_perceiver: bool = False,
        perceiver_num_queries: int = 64,
        perceiver_num_layers: int = 1,
        # ---- distillation weights (all 0 in Stage 2) ----
        distill_gt_w: float = 0.0,
        distill_vision_w: float = 0.0,
        distill_query_w: float = 0.0,
        distill_waypoint_w: float = 0.0,
        # ---- misc ----
        variant: Optional[str] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["vision_model", "language_model", "lang_llm"])

        # ------------------------------------------------------------------ #
        # 1. Student DrivingModel (will be frozen after loading Stage 1 ckpt)
        # ------------------------------------------------------------------ #
        self.student = StudentDrivingModel(
            vision_model=vision_model,
            language_model=language_model,
            lr=lr, vision_lr=vision_lr,
            weight_decay=weight_decay, betas=betas, pct_start=pct_start,
            speed_wps_mode=speed_wps_mode,
            predict_route_as_wps=predict_route_as_wps,
            speed_as_input=speed_as_input,
            new_layer_norm_minmax=new_layer_norm_minmax,
            route_as=route_as,
            enable_language=enable_language,
        )

        assert stage1_ckpt, "stage1_ckpt must be provided"
        self._load_student_stage1(stage1_ckpt)
        self.student.eval()
        for p in self.student.parameters():
            p.requires_grad = False
        print(f"[LanguageDistill] Frozen student params: {sum(1 for _ in self.student.parameters())}")

        # ------------------------------------------------------------------ #
        # 2. New Language LLM (trainable)
        # ------------------------------------------------------------------ #
        assert lang_llm is not None, "lang_llm must be provided"
        self.lang_llm = lang_llm

        # ------------------------------------------------------------------ #
        # 4. Projection layers (if frozen student hidden_size != lang_llm hidden_size)
        # ------------------------------------------------------------------ #
        s_hidden = self.student.language_model.hidden_size
        l_hidden = self.lang_llm.hidden_size

        self.vis_proj_to_lang: nn.Module = (
            nn.Linear(s_hidden, l_hidden, bias=False) if s_hidden != l_hidden else nn.Identity()
        )
        self.adp_proj_to_lang: nn.Module = (
            nn.Linear(s_hidden, l_hidden, bias=False) if s_hidden != l_hidden else nn.Identity()
        )

        # ------------------------------------------------------------------ #
        # 5. Perceiver Resampler (optional) — compress vision tokens
        # ------------------------------------------------------------------ #
        self.use_perceiver = use_perceiver
        self.perceiver = (
            PerceiverResampler(dim=s_hidden, num_queries=perceiver_num_queries, num_layers=perceiver_num_layers)
            if use_perceiver else None
        )

        # ------------------------------------------------------------------ #
        # Hyper-params
        # ------------------------------------------------------------------ #
        self.lr          = lr
        self.weight_decay = weight_decay
        self.betas       = betas
        self.pct_start   = pct_start

    # ------------------------------------------------------------------ #
    # Stage 1 checkpoint loading
    # ------------------------------------------------------------------ #

    def _load_student_stage1(self, ckpt_path: str):
        import os
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        if os.path.isdir(ckpt_path):
            pytorch_model_pt = os.path.join(ckpt_path, "pytorch_model.pt")
            if os.path.exists(pytorch_model_pt):
                state_dict = torch.load(pytorch_model_pt, map_location="cpu")
            else:
                state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)
            if any(k.startswith("module.") for k in state_dict):
                state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)

        # Filter for student.* keys and strip the prefix
        student_sd = {}
        for k, v in state_dict.items():
            if k.startswith("student."):
                student_sd[k[len("student."):]] = v

        if not student_sd:
            # Fallback: try loading entire state dict (for DrivingModel ckpt)
            student_sd = state_dict

        missing, unexpected = self.student.load_state_dict(student_sd, strict=False)
        if missing:
            print(f"[LanguageDistill] Student missing keys ({len(missing)}): {missing[:5]} …")
        if unexpected:
            print(f"[LanguageDistill] Student unexpected keys ({len(unexpected)}): {unexpected[:5]} …")
        print(f"\033[92m[LanguageDistill] Frozen student loaded from: {ckpt_path}\033[0m")

    # ------------------------------------------------------------------ #
    # Build student input from teacher batch
    # ------------------------------------------------------------------ #

    def _tokenize_commentary(self, teacher_batch):
        """Tokenize teacher's answer text for language CE loss.

        Uses lang_llm's tokenizer for vocabulary consistency.
        """
        try:
            ans_strings = teacher_batch.driving_label.answer.language_string
        except AttributeError:
            return None, None
        if not ans_strings or all(not s for s in ans_strings):
            return None, None

        try:
            pr_strings = teacher_batch.driving_input.prompt.language_string
        except AttributeError:
            pr_strings = [""] * len(ans_strings)

        cleaned = []
        for i, s in enumerate(ans_strings):
            if s.strip() == "Waypoints:":
                cleaned.append("")
            elif s.startswith("A: "):
                a_text = s[3:].strip()
                q_text = ""
                if i < len(pr_strings) and pr_strings[i]:
                    p = pr_strings[i]
                    q_marker = " Q: "
                    if q_marker in p:
                        q_text = p.split(q_marker, 1)[1].strip() + " "
                cleaned.append(f"Q: {q_text}A: {a_text}")
            else:
                s = s.replace("Waypoints:", "").strip()
                cleaned.append(s if s else "")
        if not any(cleaned):
            return None, None

        tok = self.lang_llm.tokenizer
        out = tok(
            cleaned,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=200,
            add_special_tokens=False,
        )
        bos = torch.full((out['input_ids'].size(0), 1), tok.bos_token_id, dtype=out['input_ids'].dtype)
        input_ids = torch.cat([bos, out['input_ids']], dim=1)
        attn_mask = torch.cat([torch.ones(bos.size(0), 1, dtype=out['attention_mask'].dtype), out['attention_mask']], dim=1)
        return input_ids.to(self.device), attn_mask.to(self.device)

    def _make_student_input(self, teacher_batch: TeacherDrivingExample):
        """Convert teacher batch to StudentDrivingInput (same as DistillDrivingModel)."""
        d_in  = teacher_batch.driving_input
        d_lbl = teacher_batch.driving_label

        B = d_in.camera_images.size(0)

        raw = d_lbl.image_ff_cropped
        if raw is None:
            raise RuntimeError("distillation expects DrivingLabel.image_ff_cropped")
        imgs = raw.float()
        if imgs.dim() == 4:
            imgs = imgs.unsqueeze(1)
        imgs = imgs.unsqueeze(2)

        speed = d_in.vehicle_speed
        if speed.dim() == 1:
            speed = speed.unsqueeze(-1)

        tgt = d_in.target_point
        if tgt.dim() == 2:
            tgt = tgt.unsqueeze(1)

        intrinsics = d_in.camera_intrinsics
        if intrinsics.dim() == 3:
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
            map_route        = tgt,
            target_point     = d_in.target_point if d_in.target_point.dim() == 2
                               else d_in.target_point[:, 0],
        )

        wps   = d_lbl.waypoints
        route = d_lbl.path
        F_s   = self.student.adaptors.driving.future_speed_waypoints
        wps_student = wps[:, :F_s]
        time_delta = torch.zeros(B, F_s, device=wps.device)
        diffs = wps_student[:, 1:] - wps_student[:, :-1]
        dists = diffs.norm(dim=-1, keepdim=True)
        wps_1d = torch.cat([torch.zeros(B, 1, 1, device=wps.device), dists.cumsum(1)], dim=1)
        wps_1d = torch.cat([wps_1d, torch.zeros_like(wps_1d)], dim=-1)

        lang_tokens, lang_mask = self._tokenize_commentary(teacher_batch)

        student_label = StudentDrivingLabel(
            time_delta_sec = time_delta,
            waypoints      = wps_student,
            waypoints_1d   = wps_1d,
            route_adjusted = route[:, :20],
            language_tokens = lang_tokens,
            language_attn_mask = lang_mask,
        )

        return StudentDrivingExample(
            driving_input = student_input,
            driving_label = student_label,
            run_id        = teacher_batch.run_id,
            timestamp     = torch.zeros(B, dtype=torch.int64, device=wps.device),
        )

    # ------------------------------------------------------------------ #
    # Main loss computation
    # ------------------------------------------------------------------ #

    def forward_loss(self, teacher_batch: TeacherDrivingExample) -> TrainingOutput:
        device = next(self.lang_llm.parameters()).device
        t_total = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 1. Frozen student: extract driving features
        # ------------------------------------------------------------------ #
        t0 = time.perf_counter()
        with torch.no_grad():
            student_example = self._make_student_input(teacher_batch)

            # Vision
            s_img = student_example.driving_input.camera_images
            s_vis_raw, _ = self.student.vision_model.forward(s_img, image_sizes=None)
            s_vis = self.student.language_projection(s_vis_raw)
            if self.perceiver is not None:
                s_vis = self.perceiver(s_vis)             # 288 → 64 tokens

            # get_fixed_input_embeds = vision (+ speed + route)
            fixed_embeds, _ = self.student.get_fixed_input_embeds(
                student_example.driving_input, vision_embeds=s_vis
            )

            # Adaptor query tokens → LLM forward → processed adaptor features
            adaptor_dict = self.student.adaptors(student_example)
            adaptor_feats = self.student.forward_model(
                student_example.driving_input,
                adaptor_dict["inputs"],
                vis_emb=s_vis,
            )

        # ------------------------------------------------------------------ #
        # 2. Project to lang_llm hidden_size
        # ------------------------------------------------------------------ #
        _dtype = next(self.lang_llm.parameters()).dtype

        vis_proj = self.vis_proj_to_lang(fixed_embeds.detach().to(_dtype))
        adp_proj = self.adp_proj_to_lang(adaptor_feats.detach().to(_dtype))

        if self.global_step <= 2:
            prefix_total = vis_proj.shape[1] + adp_proj.shape[1]
            print(f"[step={self.global_step}] prefix: "
                  f"vision={s_vis.shape[1]} + speed=1 + route={student_example.driving_input.map_route.shape[1]} → fixed={fixed_embeds.shape[1]}, "
                  f"adaptor_out={adp_proj.shape[1]}, "
                  f"total_prefix={prefix_total}")

        # ------------------------------------------------------------------ #
        # 3. Language CE loss
        # ------------------------------------------------------------------ #
        lang_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        student_label = student_example.driving_label

        if student_label.language_tokens is not None:
            lang_tokens = student_label.language_tokens.long()
            lang_embeds = self.lang_llm.model.embed_tokens(lang_tokens)

            # BOS embedding
            bos_id = self.lang_llm.tokenizer.bos_token_id
            bos_embed = self.lang_llm.model.embed_tokens(
                torch.full((lang_tokens.size(0), 1), bos_id, dtype=torch.long, device=device)
            )

            # Full input: [fixed_embeds, adaptor_feats, BOS, lang_tokens]
            input_embeds = torch.cat([vis_proj, adp_proj, bos_embed, lang_embeds], dim=1)
            input_embeds = input_embeds.to(dtype=_dtype)

            out = self.lang_llm.forward(input_embeds)

            # Extract BOS + language token positions
            L = lang_embeds.size(1)                   # includes BOS
            lang_feats = out[:, -L:]                  # [B, L, D_l]  (BOS, t1, ..., t_{L-1})
            lang_logits = self.lang_llm.lm_head(lang_feats)[:, :-1]  # [B, L-1, V]
            targets = lang_tokens[:, 1:]              # [B, L-1]

            mask = student_label.language_attn_mask[:, 1:] \
                if student_label.language_attn_mask is not None \
                else torch.ones_like(targets, dtype=torch.bool, device=device)

            ce = F.cross_entropy(
                lang_logits.reshape(-1, lang_logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1, reduction="none",
            ).view(targets.shape)
            ce_masked = (ce * mask.float()).sum(-1)
            n_valid = mask.float().sum(-1).clamp_min(1)
            lang_loss = (ce_masked / n_valid).mean()

            if self.global_step % 50 == 0 or self.global_step <= 5:
                dt_total = time.perf_counter() - t_total
                tok = self.lang_llm.tokenizer
                raw_answers = teacher_batch.driving_label.answer.language_string
                for b_i in range(min(len(raw_answers), 2)):
                    tok_decoded = tok.decode(lang_tokens[b_i], skip_special_tokens=True)
                    print(f"[step={self.global_step}][b={b_i}] raw: {raw_answers[b_i][:120]}")
                    print(f"[step={self.global_step}][b={b_i}] tok: {tok_decoded[:120]}")
                print(f"[step={self.global_step}] lang_ce: {lang_loss.item():.4f}  "
                      f"time={dt_total*1000:.0f}ms")

        # ------------------------------------------------------------------ #
        # 4. Total loss (only language)
        # ------------------------------------------------------------------ #
        total_loss = lang_loss

        ones = lambda v: torch.ones(1, dtype=torch.long, device=v.device)
        combined = {
            "lang_ce_loss": (lang_loss.unsqueeze(0), ones(lang_loss)),
        }
        base_summary = summarise_losses(combined)
        return TrainingOutput(
            loss=total_loss,
            loss_values=base_summary.loss_values,
            loss_counts=base_summary.loss_counts,
            loss_averages={
                **base_summary.loss_averages,
                "lang_ce": lang_loss.detach(),
            },
        )

    # ------------------------------------------------------------------ #
    # Lightning hooks
    # ------------------------------------------------------------------ #

    def training_step(self, batch, _batch_idx=0):
        output = self.forward_loss(batch)
        self._log_output(output, "train")
        self.log("train/loss", output.loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": output.loss}

    def validation_step(self, batch, _batch_idx=0):
        output = self.forward_loss(batch)
        self._log_output(output, "val")
        self.log("val/loss", output.loss, on_step=False, on_epoch=True, prog_bar=True)
        return {"loss": output.loss}

    def _log_output(self, output, mode):
        losses = {k: v.detach() for k, v in output.loss_averages.items()}
        counts = {k: v.detach().sum() for k, v in output.loss_counts.items()}
        losses["loss"] = output.loss.detach()
        counts["loss"] = 1
        for k, v in sorted(losses.items()):
            self.log(f"{mode}_losses/{k}", v,
                     batch_size=counts.get(k, 1), sync_dist=True, add_dataloader_idx=False)

    # ------------------------------------------------------------------ #
    # Optimizer: only lang_llm + projections
    # ------------------------------------------------------------------ #

    def configure_optimizers(self):
        param_groups = [
            ParamGroup(r"^lang_llm\..*", self.lr, self.weight_decay),
            ParamGroup(r"^(vis_proj_to_lang|adp_proj_to_lang|perceiver)\..*", self.lr, self.weight_decay),
        ]
        optimizer_class = (
            FusedAdam if isinstance(self.trainer.strategy, pl.strategies.DeepSpeedStrategy)
            else torch.optim.AdamW
        )
        optimizer = optimizer_class(
            configure_params_groups(self, param_groups, verbose=False),
            betas=self.betas,
        )
        lrs = [pg["lr"] for pg in optimizer.param_groups]
        max_steps = (
            self.trainer.estimated_stepping_batches
            if self.trainer.max_steps == -1
            else self.trainer.max_steps
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lrs, total_steps=max_steps, pct_start=self.pct_start
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "frequency": 1, "interval": "step"},
        }
