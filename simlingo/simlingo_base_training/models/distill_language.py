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
        # ---- teacher (loaded only when use_kl_distill=True) ----
        teacher_ckpt: str = "",
        # ---- Stage 2 pretrained weights (optional) ----
        stage2_ckpt: str = "",
        # ---- perceiver ----
        use_perceiver: bool = False,
        perceiver_num_queries: int = 64,
        perceiver_num_layers: int = 1,
        # ---- KL distillation ----
        use_kl_distill: bool = False,
        kl_temperature: float = 1.0,
        kl_loss_weight: float = 1.0,
        # ---- On-policy KL distillation ----
        on_policy_kl: bool = False,
        on_policy_kl_temperature: float = 1.0,
        on_policy_kl_weight: float = 1.0,
        on_policy_max_new_tokens: int = 30,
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
        if enable_language:
            raise ValueError(
                "LanguageDistillModel uses a separate language LLM; "
                "the frozen driving student's internal language path must stay disabled."
            )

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
        # 6. KL distillation (optional)
        # ------------------------------------------------------------------ #
        self.use_kl_distill = use_kl_distill
        self.kl_temperature = kl_temperature
        self.kl_loss_weight = kl_loss_weight
        if use_kl_distill:
            assert teacher_ckpt, "teacher_ckpt required for KL distillation"
            teacher = self._load_teacher(teacher_ckpt)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            self.teacher = teacher
        else:
            self.teacher = None

        # ------------------------------------------------------------------ #
        # 6b. On-policy KL distillation (optional)
        # ------------------------------------------------------------------ #
        self.on_policy_kl = on_policy_kl
        self.on_policy_kl_temperature = on_policy_kl_temperature
        self.on_policy_kl_weight = on_policy_kl_weight
        self.on_policy_max_new_tokens = on_policy_max_new_tokens
        if on_policy_kl_temperature <= 0:
            raise ValueError("on_policy_kl_temperature must be positive.")
        if on_policy_kl_weight < 0:
            raise ValueError("on_policy_kl_weight must be non-negative.")
        if on_policy_max_new_tokens < 1:
            raise ValueError("on_policy_max_new_tokens must be positive.")
        if on_policy_kl and self.teacher is None:
            assert teacher_ckpt, "teacher_ckpt required for on-policy KL"
            teacher = self._load_teacher(teacher_ckpt)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            self.teacher = teacher

        # ------------------------------------------------------------------ #
        # 7. Stage 2 checkpoint (optional weights-only init)
        # ------------------------------------------------------------------ #
        if stage2_ckpt:
            self._load_stage2_weights(stage2_ckpt)

        # ------------------------------------------------------------------ #
        # Hyper-params
        # ------------------------------------------------------------------ #
        self.lr          = lr
        self.weight_decay = weight_decay
        self.betas       = betas
        self.pct_start   = pct_start

    # ------------------------------------------------------------------ #
    # Teacher loading (for KL distillation)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_teacher(ckpt_path: str):
        import os, hydra
        from omegaconf import OmegaConf
        from transformers import AutoProcessor
        from simlingo_training.models.driving import DrivingModel as TeacherModel

        if os.path.isdir(ckpt_path):
            pytorch_model_pt = os.path.join(ckpt_path, "pytorch_model.pt")
            if os.path.exists(pytorch_model_pt):
                state_dict = torch.load(pytorch_model_pt, map_location="cpu")
            else:
                from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
                state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)
            if any(k.startswith("module.") for k in state_dict):
                state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
            run_dir = os.path.dirname(os.path.dirname(ckpt_path))
            hydra_cfg_path = os.path.join(run_dir, ".hydra", "config.yaml")
            cfg = OmegaConf.load(hydra_cfg_path)
            vision_variant = cfg.model.vision_model.variant
            processor = AutoProcessor.from_pretrained(vision_variant, trust_remote_code=True)
            _tok = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
            _tok.add_special_tokens({'additional_special_tokens': [
                '<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>', '<ORG_WAYPOINTS>',
                '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>', '<TARGET_POINT>',
            ]})
            _tok.padding_side = "left"
            teacher = hydra.utils.instantiate(
                cfg.model, cfg_data_module=cfg.data_module, processor=processor, cache_dir=None, _recursive_=False,
            )
            teacher.load_state_dict(state_dict, strict=False)
            print(f"\033[92m[LanguageDistill] Teacher loaded: {ckpt_path}\033[0m")
            return teacher

        try:
            teacher = TeacherModel.load_from_checkpoint(ckpt_path, map_location="cpu", strict=False)
            return teacher
        except Exception:
            pass
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        hp = ckpt.get("hyper_parameters", {})
        teacher = TeacherModel(**hp)
        teacher.load_state_dict(state_dict, strict=False)
        print(f"\033[92m[LanguageDistill] Teacher loaded: {ckpt_path}\033[0m")
        return teacher

    # ------------------------------------------------------------------ #
    # KL loss
    # ------------------------------------------------------------------ #

    @staticmethod
    def _kl_loss(student_logits, teacher_logits, mask, tau):
        """KL divergence with temperature scaling.

        L_KL = τ² · D_KL( softmax(Z_teacher/τ) || softmax(Z_student/τ) )

        Args:
            student_logits: [B, L, V] student logits
            teacher_logits: [B, L, V] teacher logits (detached)
            mask: [B, L] attention mask (1=valid, 0=pad)
            tau: temperature
        """
        t_probs = F.softmax(teacher_logits / tau, dim=-1)
        s_log_probs = F.log_softmax(student_logits / tau, dim=-1)
        kl = F.kl_div(s_log_probs, t_probs, reduction='none', log_target=False).sum(-1)  # [B, L]
        kl_total = (kl * mask.float()).sum()       # sum over all tokens in batch
        n_valid = mask.float().sum().clamp_min(1)  # total valid tokens in batch
        return tau * tau * kl_total / n_valid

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

    def _load_stage2_weights(self, ckpt_path: str):
        """Load trainable weights (lang_llm, proj, perceiver) from a Stage 2 checkpoint."""
        import os
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        if os.path.isdir(ckpt_path):
            pt = os.path.join(ckpt_path, "pytorch_model.pt")
            if os.path.exists(pt):
                state_dict = torch.load(pt, map_location="cpu")
            else:
                state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)

        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k[len("module."):]: v for k, v in state_dict.items()}

        # When lang_llm uses LoRA, the base model weights are wrapped by PeftModel.
        # Stage 2 checkpoints saved without LoRA have keys like:
        #   lang_llm.model.layers.0.xxx
        # But the PeftModel expects them under:
        #   lang_llm.model.base_model.model.layers.0.xxx
        # Remap and load into the base model directly.
        from peft import PeftModel
        if isinstance(self.lang_llm.model, PeftModel):
            base_model = self.lang_llm.model.base_model.model
            ckpt_prefix = "lang_llm.model."
            base_sd = {}
            for k, v in state_dict.items():
                if k.startswith(ckpt_prefix):
                    base_sd[k[len(ckpt_prefix):]] = v
            missing, unexpected = base_model.load_state_dict(base_sd, strict=False)
            if missing:
                print(f"[LanguageDistill] Stage2 base_model missing keys ({len(missing)}): {missing[:5]} ...")
            if unexpected:
                print(f"[LanguageDistill] Stage2 base_model unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
            # Load remaining weights (proj, perceiver, lm_head) via the full model
            remaining_sd = {k: v for k, v in state_dict.items() if not k.startswith(ckpt_prefix)}
            missing, unexpected = self.load_state_dict(remaining_sd, strict=False)
        else:
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[LanguageDistill] Stage2 missing keys ({len(missing)}): {missing[:5]} ...")
        if unexpected:
            print(f"[LanguageDistill] Stage2 unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
        print(f"\033[92m[LanguageDistill] Stage2 weights loaded from: {ckpt_path}\033[0m")

    # ------------------------------------------------------------------ #
    # Build student input from teacher batch
    # ------------------------------------------------------------------ #

    def _tokenize_commentary(self, teacher_batch):
        """Tokenize teacher's answer text for language CE loss.

        Returns (input_ids [B, L], loss_mask [B, L]).
        loss_mask: 1 = train on this position being predicted (as target), 0 = ignore.

        QA mode:     [Q_tokens, BOS, A_tokens]   loss on A only
        Commentary:  [BOS, text_tokens]           loss on all
        Waypoints:   [BOS]                        loss 0 (no language)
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

        tok = self.lang_llm.tokenizer
        bos_id = tok.bos_token_id
        pad_id = tok.pad_token_id or 0

        all_ids, all_masks = [], []
        for i, s in enumerate(ans_strings):
            if s.strip() == "Waypoints:":
                all_ids.append([bos_id])
                all_masks.append([0])
            elif s.startswith("A: "):
                # QA mode: extract Q from prompt, build [Q, BOS, A]
                a_text = s[3:].strip()
                q_text = ""
                if i < len(pr_strings) and pr_strings[i]:
                    p = pr_strings[i]
                    q_marker = " Q: "
                    if q_marker in p:
                        raw = p.split(q_marker, 1)[1]
                        # Strip chat template tokens (<...>) and trailing \n
                        import re
                        raw = re.sub(r'<[^>]*>', '', raw).strip()
                        # Stop at first newline (template boundary)
                        raw = raw.split('\n')[0].strip()
                        q_text = raw + " "
                q_tokens = tok.encode(f"Q: {q_text}", add_special_tokens=False)
                a_tokens = tok.encode(f"A: {a_text}", add_special_tokens=False)
                all_ids.append(q_tokens + [bos_id] + a_tokens)
                all_masks.append([0] * len(q_tokens) + [0] + [1] * len(a_tokens))
            else:
                # Commentary mode: [BOS, text]
                text = s.replace("Waypoints:", "").strip()
                if text:
                    t_tokens = tok.encode(text, add_special_tokens=False)
                    all_ids.append([bos_id] + t_tokens)
                    all_masks.append([1] + [1] * len(t_tokens))
                else:
                    all_ids.append([bos_id])
                    all_masks.append([0])

        if not any(ids for ids in all_ids):
            return None, None

        max_len = max(len(ids) for ids in all_ids)
        B = len(all_ids)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        loss_mask = torch.zeros(B, max_len, dtype=torch.float)

        for b, (ids, m) in enumerate(zip(all_ids, all_masks)):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
            loss_mask[b, :L] = torch.tensor(m, dtype=torch.float)

        return input_ids.to(self.device), loss_mask.to(self.device)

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
        # Always compute GT CE loss (teacher-forcing) as anchor
        output = self._teacher_forcing_forward_loss(teacher_batch)
        if self.on_policy_kl:
            op_output = self._on_policy_forward_loss(teacher_batch)
            output = TrainingOutput(
                loss=output.loss + op_output.loss,
                loss_values={**output.loss_values, **op_output.loss_values},
                loss_counts={**output.loss_counts, **op_output.loss_counts},
                loss_averages={**output.loss_averages, **op_output.loss_averages},
            )
        return output

    def _on_policy_forward_loss(self, teacher_batch: TeacherDrivingExample) -> TrainingOutput:
        B = teacher_batch.driving_input.camera_images.size(0)
        device = next(self.lang_llm.parameters()).device
        _dtype = next(self.lang_llm.parameters()).dtype
        t_total = time.perf_counter()

        # ---- 1. [no_grad] frozen student features ----
        with torch.no_grad():
            student_example = self._make_student_input(teacher_batch)
            s_img = student_example.driving_input.camera_images
            s_vis_raw, _ = self.student.vision_model.forward(s_img, image_sizes=None)
            s_vis = self.student.language_projection(s_vis_raw)
            if self.perceiver is not None:
                s_vis = self.perceiver(s_vis)
            fixed_embeds, _ = self.student.get_fixed_input_embeds(
                student_example.driving_input, vision_embeds=s_vis)
            adaptor_dict = self.student.adaptors(student_example)
            adaptor_feats = self.student.forward_model(
                student_example.driving_input, adaptor_dict["inputs"], vis_emb=s_vis)

        vis_proj = self.vis_proj_to_lang(fixed_embeds.detach().to(_dtype))
        adp_proj = self.adp_proj_to_lang(adaptor_feats.detach().to(_dtype))
        prefix = torch.cat([vis_proj, adp_proj], dim=1)

        # ---- 2. [no_grad] greedy generate rollout ----
        tok = self.lang_llm.tokenizer
        bos_id = tok.bos_token_id
        eos_id = tok.eos_token_id or 0
        bos_embed = self.lang_llm.model.embed_tokens(
            torch.tensor([[bos_id]], device=device)).expand(B, 1, -1).to(_dtype)

        with torch.no_grad():
            gen_ids, _ = self.lang_llm.greedy_sample(
                torch.cat([prefix, bos_embed], dim=1),
                eos_token_id=eos_id,
                max_new_tokens=self.on_policy_max_new_tokens,
            )

        valid_mask = (gen_ids != eos_id) & (gen_ids != (tok.pad_token_id or 0))
        if valid_mask.sum() == 0:
            loss = torch.tensor(0.0, device=device, dtype=_dtype)
            ones = lambda v: torch.ones(1, dtype=torch.long, device=v.device)
            return TrainingOutput(loss=loss, loss_values={"on_policy_kl_loss": loss.unsqueeze(0)},
                                  loss_counts={"on_policy_kl_loss": ones(loss)},
                                  loss_averages={"on_policy_kl": loss.detach()})

        gen_texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
        gen_texts = [t.split('<|im_end|>')[0].strip() for t in gen_texts]

        # ---- 3. Construct modified teacher prompts ----
        q_prompts = teacher_batch.driving_input.prompt_inference.language_string
        tea_tok = self.teacher.tokenizer

        new_prompts = []
        for i in range(B):
            q = q_prompts[i] if q_prompts and i < len(q_prompts) else ""
            new_prompts.append(q + gen_texts[i] + " Waypoints:<|im_end|>\n")

        tea_enc = tea_tok(new_prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        tea_ids = tea_enc["input_ids"].to(device)
        tea_valid = tea_enc.get("attention_mask",
            (tea_ids != (tea_tok.pad_token_id or 0))).to(device)

        # Re-tokenize rollout text alone to get per-sample rollout lengths
        rollout_enc = tea_tok(gen_texts, padding=True, return_tensors="pt", add_special_tokens=False)
        rollout_lens = rollout_enc["attention_mask"].sum(dim=1).to(device)  # [B]

        # Find assistant answer start positions in tea_ids
        asst_str = '<|im_start|>assistant\n'
        asst_tok_ids = tea_tok(asst_str, add_special_tokens=False)["input_ids"]
        if not asst_tok_ids:
            raise RuntimeError("Teacher tokenizer produced no assistant-marker tokens.")
        asst_len = len(asst_tok_ids)
        asst_tok_tensor = torch.tensor(asst_tok_ids, device=device)
        answer_start = torch.full((B,), -1, dtype=torch.long, device=device)
        for b in range(B):
            seq = tea_ids[b]
            for pos in range(seq.size(0) - asst_len + 1):
                if (seq[pos:pos + asst_len] == asst_tok_tensor).all():
                    answer_start[b] = pos + asst_len
                    break

        missing_markers = (answer_start < 0).nonzero(as_tuple=True)[0]
        if missing_markers.numel() > 0:
            raise RuntimeError(
                "Could not locate the assistant answer marker in teacher prompts for "
                f"batch rows {missing_markers.tolist()}."
            )
        # Build loss_masking: True only for rollout tokens
        loss_masking = torch.zeros_like(tea_ids, dtype=torch.bool, device=device)
        for b in range(B):
            start = answer_start[b]
            end = min(start + rollout_lens[b], tea_valid[b].sum().item())
            if end > start:
                loss_masking[b, start:end] = True

        # ---- 4. [no_grad] teacher forward with modified prompt ----
        from simlingo_training.utils.custom_types import LanguageLabel, DrivingInput
        modified_prompt = LanguageLabel(
            phrase_ids=tea_ids,
            phrase_valid=tea_valid.bool(),
            phrase_mask=tea_valid.bool(),
            placeholder_values=teacher_batch.driving_input.prompt.placeholder_values,
            language_string=new_prompts,
            loss_masking=loss_masking,
        )
        modified_di = DrivingInput(
            camera_images=teacher_batch.driving_input.camera_images,
            image_sizes=teacher_batch.driving_input.image_sizes,
            camera_intrinsics=teacher_batch.driving_input.camera_intrinsics,
            camera_extrinsics=teacher_batch.driving_input.camera_extrinsics,
            vehicle_speed=teacher_batch.driving_input.vehicle_speed,
            target_point=teacher_batch.driving_input.target_point,
            prompt=modified_prompt,
            prompt_inference=teacher_batch.driving_input.prompt_inference,
        )

        with torch.no_grad():
            t_adaptor_dict = self.teacher.adaptors(modified_di, inference=False)
            _, t_logits, _ = self.teacher.forward_model_with_vis(modified_di, t_adaptor_dict)

        n_driving = sum(self.teacher.adaptors.driving.sizes.values())
        t_lang_logits = t_logits[:, :-n_driving, :]  # [B, L_lang, V]
        tea_kl_mask = loss_masking[:, 1:]  # shift for next-token prediction

        # ---- 5. [with grad] student re-forward with rollout tokens ----
        gen_embeds = self.lang_llm.model.embed_tokens(gen_ids).to(_dtype)
        stu_input = torch.cat([prefix, bos_embed, gen_embeds], dim=1)
        _, stu_full_logits = self.lang_llm.forward_with_logits(stu_input)
        L_gen = gen_ids.size(1)
        stu_rollout_logits = stu_full_logits[:, -(L_gen + 1):-1, :]  # [B, L_gen, V]

        # ---- 6. Per-sample align and compute KL ----
        if t_lang_logits.size(-1) != stu_rollout_logits.size(-1):
            raise RuntimeError(
                "On-policy KL requires teacher and student to share a vocabulary: "
                f"teacher={t_lang_logits.size(-1)}, student={stu_rollout_logits.size(-1)}."
            )
        tea_list, stu_list, mask_list = [], [], []
        for b in range(B):
            L = min(L_gen, int(rollout_lens[b].item()))
            if L == 0:
                continue
            t_start = int(answer_start[b].item()) - 1
            if t_start < 0 or t_start + L > t_lang_logits.size(1):
                continue
            tea_positions = tea_kl_mask[b, t_start:t_start + L]
            stu_positions = valid_mask[b, :L]
            combined = stu_positions & tea_positions
            if combined.sum() == 0:
                continue
            tea_list.append(t_lang_logits[b, t_start:t_start + L][combined])
            stu_list.append(stu_rollout_logits[b, :L][combined])
            mask_list.append(combined[combined].float())

        if not tea_list:
            kl_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        else:
            tea_cat = torch.cat(tea_list, dim=0).unsqueeze(0)
            stu_cat = torch.cat(stu_list, dim=0).unsqueeze(0)
            mask_cat = torch.cat(mask_list, dim=0).unsqueeze(0)
            kl_loss = self._kl_loss(stu_cat, tea_cat, mask_cat, self.on_policy_kl_temperature)

        total_loss = self.on_policy_kl_weight * kl_loss

        # ---- 7. Logging ----
        if self.global_step % 50 == 0 or self.global_step <= 5:
            dt = time.perf_counter() - t_total
            avg_len = rollout_lens.float().mean().item()
            sample = tok.decode(gen_ids[0, :int(valid_mask[0].sum().item())],
                                skip_special_tokens=True) if valid_mask[0].sum() > 0 else "<empty>"
            print(f"[step={self.global_step}] on-policy kl={kl_loss.item():.4f}  "
                  f"avg_len={avg_len:.1f}  time={dt*1000:.0f}ms")
            print(f"[step={self.global_step}] rollout[0]: {sample[:120]}")

        ones = lambda v: torch.ones(1, dtype=torch.long, device=v.device)
        combined_loss = {"on_policy_kl_loss": (kl_loss.unsqueeze(0), ones(kl_loss))}
        base = summarise_losses(combined_loss)
        return TrainingOutput(
            loss=total_loss,
            loss_values=base.loss_values,
            loss_counts=base.loss_counts,
            loss_averages={**base.loss_averages, "on_policy_kl": kl_loss.detach()},
        )

    def _teacher_forcing_forward_loss(self, teacher_batch: TeacherDrivingExample) -> TrainingOutput:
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
        ce_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        kl_loss = torch.tensor(0.0, device=device, dtype=_dtype)
        student_label = student_example.driving_label

        if student_label.language_tokens is not None:
            lang_tokens = student_label.language_tokens.long()
            lang_embeds = self.lang_llm.model.embed_tokens(lang_tokens)

            # Full input: [fixed_embeds, adaptor_feats, lang_tokens]
            #   lang_tokens already includes BOS from _tokenize_commentary
            input_embeds = torch.cat([vis_proj, adp_proj, lang_embeds], dim=1)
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
            ce_loss = (ce_masked / n_valid).mean()

            # ---- KL distillation (optional) ----
            if self.use_kl_distill and self.teacher is not None:
                _ss = self.global_step
                if _ss <= 3: print(f"[step={_ss}] KL: teacher found, extracting logits...")
                with torch.no_grad():
                    t_adaptor_dict = self.teacher.adaptors(teacher_batch, inference=False)
                    _, t_adaptor_logits, _ = self.teacher.forward_model_with_vis(
                        teacher_batch.driving_input, t_adaptor_dict
                    )
                    # Extract answer-only logits using loss_masking
                    loss_mask = teacher_batch.driving_input.prompt.loss_masking  # [B, L_prompt]
                    # Adaptor output positions: loss_mask positions are in the language portion
                    n_driving = sum(self.teacher.adaptors.driving.sizes.values())
                    t_lang_all = t_adaptor_logits[:, :-n_driving, :]  # [B, L_lang, V]
                    # Find answer positions: loss_masking=True tokens, shifted by 1 for next-token pred
                    answer_mask = loss_mask[:, 1:]  # [B, L_prompt-1]  position i→target i+1
                    # Extract logits at answer positions for each sample
                    t_answer_list = []
                    for b in range(t_lang_all.size(0)):
                        a_pos = answer_mask[b].nonzero(as_tuple=True)[0]
                        if a_pos.numel() > 0 and a_pos.max() < t_lang_all.size(1):
                            t_answer_list.append(t_lang_all[b, a_pos])  # [L_b, V]
                    if _ss <= 3:
                        lens = [t.size(0) for t in t_answer_list] if t_answer_list else []
                        print(f"[step={_ss}] KL: t_lang_all={t_lang_all.shape}, "
                              f"answer_samples={len(t_answer_list)}, lens=[{min(lens) if lens else 0}..{max(lens) if lens else 0}]")
                    if not t_answer_list:
                        t_answer_list = None

                # Per-sample alignment for KL.
                #   Student mask marks A positions (1=valid, 0=Q/BOS/padding).
                #   Student logits from first mask=1 position predict A tokens.
                #   Teacher logits from t_pre predict A content tokens.
                #   → s_log[start:] ↔ t_log[t_pre:]
                if t_answer_list is not None and t_answer_list[0].size(1) == lang_logits.size(2):
                    t_pre = 3  # <|im_start|>assistant\n
                    all_kl, all_valid = [], []
                    for b in range(len(t_answer_list)):
                        m_stu = int(mask[b].sum().item())
                        if m_stu == 0:
                            continue
                        t_len = t_answer_list[b].size(0)
                        # First valid student logit position (where mask==1)
                        s_start = mask[b].nonzero(as_tuple=True)[0][0].item()
                        na = min(lang_logits.size(1) - s_start, m_stu, t_len - t_pre)
                        if _ss <= 2:
                            t_phrase_ids = teacher_batch.driving_input.prompt.phrase_ids[b]
                            a_pos = loss_mask[b].nonzero(as_tuple=True)[0]
                            t_answer_tokens = t_phrase_ids[a_pos]
                            t_commentary = t_answer_tokens[t_pre:t_pre + na]
                            # Student tokens: skip Q prefix, match at first valid position
                            s_full_tokens = student_label.language_tokens[b]
                            s_commentary = s_full_tokens[s_start + 1:s_start + 1 + na]
                            match_n = (t_commentary == s_commentary).sum().item()
                            t_txt = self.lang_llm.tokenizer.decode(t_commentary, skip_special_tokens=True)
                            s_txt = self.lang_llm.tokenizer.decode(s_commentary, skip_special_tokens=True)
                            print(f"[step={_ss}][b={b}] s_start={s_start} match={match_n}/{na} "
                                  f"tea_ids(0)={t_commentary[0].item()} stu_ids(0)={s_commentary[0].item()}")
                            print(f"[step={_ss}][b={b}] tea: {t_txt[:100]}")
                            print(f"[step={_ss}][b={b}] stu: {s_txt[:100]}")
                        if na > 0:
                            m_valid = mask[b, s_start:s_start + na].float()
                            t_log = t_answer_list[b][t_pre:t_pre + na]
                            s_log = lang_logits[b, s_start:s_start + na]
                            if m_valid.sum() > 0:
                                kl_per = F.kl_div(
                                    F.log_softmax(s_log / self.kl_temperature, dim=-1),
                                    F.softmax(t_log / self.kl_temperature, dim=-1),
                                    reduction='none', log_target=False
                                ).sum(-1) * m_valid
                                all_kl.append(kl_per.sum())
                                all_valid.append(m_valid.sum())
                    if all_kl:
                        kl_loss = (self.kl_temperature ** 2) * sum(all_kl) / sum(all_valid)

            if self.global_step % 50 == 0 or self.global_step <= 5:
                dt_total = time.perf_counter() - t_total
                tok = self.lang_llm.tokenizer
                raw_answers = teacher_batch.driving_label.answer.language_string
                for b_i in range(min(len(raw_answers), 2)):
                    tok_decoded = tok.decode(lang_tokens[b_i], skip_special_tokens=True)
                    print(f"[step={self.global_step}][b={b_i}] raw: {raw_answers[b_i][:120]}")
                    print(f"[step={self.global_step}][b={b_i}] tok: {tok_decoded[:120]}")
                print(f"[step={self.global_step}] ce={ce_loss.item():.4f}  kl={kl_loss.item():.4f}  "
                      f"time={dt_total*1000:.0f}ms")

        # ------------------------------------------------------------------ #
        # 4. Total loss (CE + weighted KL)
        # ------------------------------------------------------------------ #
        total_loss = ce_loss + self.kl_loss_weight * kl_loss

        ones = lambda v: torch.ones(1, dtype=torch.long, device=v.device)
        combined = {
            "lang_ce_loss": (ce_loss.unsqueeze(0), ones(ce_loss)),
            "lang_kl_loss": (kl_loss.unsqueeze(0), ones(kl_loss)),
        }
        base_summary = summarise_losses(combined)
        return TrainingOutput(
            loss=total_loss,
            loss_values=base_summary.loss_values,
            loss_counts=base_summary.loss_counts,
            loss_averages={
                **base_summary.loss_averages,
                "lang_ce": ce_loss.detach(),
                "lang_kl": kl_loss.detach(),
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
