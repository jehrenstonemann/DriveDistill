"""nuScenes RT-VLA student distilled from OmniDrive scene carriers.

The distillation interface is identical to OmniDrive's VLM context: 256
object carriers, one 74-D ego-state token and 256 map carriers.  The teacher
carrier query seeds are copied once and frozen, so same-index carrier feature
regression has a defined semantic origin.  Detection/lane task queries and
Hungarian matching are intentionally absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _masked_smooth_l1(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if prediction.shape != target.shape or mask.shape != prediction.shape[:-1]:
        raise ValueError(
            f"trajectory/mask mismatch: {tuple(prediction.shape)}, "
            f"{tuple(target.shape)}, {tuple(mask.shape)}"
        )
    loss = F.smooth_l1_loss(
        prediction.float(), target.detach().float(), reduction="none"
    )
    valid = mask.to(device=loss.device, dtype=loss.dtype).unsqueeze(-1)
    return (loss * valid).sum() / (valid.sum() * prediction.size(-1)).clamp_min(1.0)


def _normalized_mse(student: Tensor, teacher: Tensor) -> Tensor:
    if student.shape != teacher.shape:
        raise ValueError(
            f"distillation shape mismatch: {tuple(student.shape)} != {tuple(teacher.shape)}"
        )
    student = F.layer_norm(student.float(), (student.size(-1),))
    teacher = F.layer_norm(teacher.detach().float(), (teacher.size(-1),))
    return F.mse_loss(student, teacher)


def _load_carrier_seeds(
    path: str,
    count: int,
    hidden_size: int,
    allow_random: bool,
) -> Tuple[Tensor, Tensor]:
    if path:
        seed_path = Path(path).expanduser()
        if not seed_path.is_file():
            raise FileNotFoundError(f"missing OmniDrive carrier seed file: {seed_path}")
        try:
            payload = torch.load(seed_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(seed_path, map_location="cpu")
        object_seed = payload.get("object_query_seed")
        map_seed = payload.get("map_query_seed")
        expected = (count, hidden_size)
        if not torch.is_tensor(object_seed) or tuple(object_seed.shape) != expected:
            raise ValueError(f"object seed must have shape {expected}")
        if not torch.is_tensor(map_seed) or tuple(map_seed.shape) != expected:
            raise ValueError(f"map seed must have shape {expected}")
        return object_seed.float(), map_seed.float()
    if not allow_random:
        raise ValueError(
            "teacher_seed_path is required for training; generate it with "
            "cache_omnidrive_teacher.py"
        )
    generator = torch.Generator().manual_seed(0)
    return (
        0.02 * torch.randn(count, hidden_size, generator=generator),
        0.02 * torch.randn(count, hidden_size, generator=generator),
    )


class PETRPositionEncoder(nn.Module):
    """Encode depth-lifted camera grid points in the current ego frame."""

    def __init__(
        self,
        hidden_size: int = 256,
        depth_bins: int = 64,
        position_range: Sequence[float] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
    ):
        super().__init__()
        self.depth_bins = int(depth_bins)
        self.register_buffer(
            "position_range", torch.as_tensor(position_range, dtype=torch.float32),
            persistent=False,
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.depth_bins * 3, 1024),
            nn.SiLU(),
            nn.Linear(1024, hidden_size),
            nn.LayerNorm(hidden_size),
        )

    def forward(
        self,
        intrinsics: Tensor,
        ego_to_camera: Tensor,
        history_to_current: Tensor,
        image_hw: Tuple[int, int],
        grid_hw: Tuple[int, int],
    ) -> Tensor:
        if intrinsics.ndim != 5 or ego_to_camera.ndim != 5:
            raise ValueError("calibration tensors must be [B,T,N,4,4]")
        bsz, frames, cameras = intrinsics.shape[:3]
        grid_h, grid_w = grid_hw
        image_h, image_w = image_hw
        device = intrinsics.device

        xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) * (
            float(image_w) / grid_w
        )
        ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) * (
            float(image_h) / grid_h
        )
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        depth = torch.linspace(1.0, 60.0, self.depth_bins, device=device)
        pixels = torch.stack(
            [
                xx[..., None] * depth,
                yy[..., None] * depth,
                torch.ones_like(xx)[..., None] * depth,
                torch.ones_like(xx)[..., None] * torch.ones_like(depth),
            ],
            dim=-1,
        ).reshape(1, 1, 1, grid_h * grid_w, self.depth_bins, 4)

        intrinsic_inv = torch.linalg.inv(intrinsics.float())
        camera_to_history = torch.linalg.inv(ego_to_camera.float())
        camera_to_current = history_to_current.float()[:, :, None] @ camera_to_history
        camera_points = torch.einsum(
            "btnij,btnpdj->btnpdi",
            intrinsic_inv,
            pixels.expand(bsz, frames, cameras, -1, -1, -1),
        )
        current_points = torch.einsum(
            "btnij,btnpdj->btnpdi", camera_to_current, camera_points
        )
        xyz = current_points[..., :3]
        lower = self.position_range[:3].to(device)
        upper = self.position_range[3:].to(device)
        normalized = ((xyz - lower) / (upper - lower)).clamp(1e-5, 1.0 - 1e-5)
        logits = torch.log(normalized / (1.0 - normalized))
        return self.mlp(logits.flatten(-2).to(dtype=self.mlp[0].weight.dtype))


class CarrierDecoder(nn.Module):
    def __init__(
        self,
        seed: Tensor,
        hidden_size: int = 256,
        layers: int = 2,
        heads: int = 8,
        feedforward: int = 1024,
    ):
        super().__init__()
        if tuple(seed.shape) != (256, hidden_size):
            raise ValueError(f"carrier seed must be [256,{hidden_size}]")
        self.query_seed = nn.Parameter(seed.clone(), requires_grad=False)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, memory: Tensor, memory_padding_mask: Optional[Tensor]) -> Tensor:
        queries = self.query_seed[None].expand(memory.size(0), -1, -1)
        output = self.decoder(
            queries.to(dtype=memory.dtype),
            memory,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.norm(output)


class EgoStateEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(74),
            nn.Linear(74, 256),
            nn.SiLU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
        )
        self.teacher_projector = nn.Linear(512, 4096)

    def forward(self, state: Tensor) -> Tuple[Tensor, Tensor]:
        token = self.encoder(state.float()).unsqueeze(1)
        return token, self.teacher_projector(token)


class DrivingExplanationHead(nn.Module):
    """Small language decoder trained from scratch on driving explanations."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 512,
        layers: int = 6,
        heads: int = 8,
        feedforward: int = 2048,
        scene_queries: int = 32,
        max_length: int = 192,
        carrier_hidden_size: int = 256,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)
        self.object_projection = nn.Linear(carrier_hidden_size, hidden_size)
        self.map_projection = nn.Linear(carrier_hidden_size, hidden_size)
        self.state_projection = nn.Linear(512, hidden_size)
        self.trajectory_projection = nn.Sequential(
            nn.Linear(2, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.trajectory_position = nn.Parameter(torch.zeros(6, hidden_size))
        self.scene_queries = nn.Parameter(torch.zeros(scene_queries, hidden_size))
        nn.init.normal_(self.trajectory_position, std=0.02)
        nn.init.normal_(self.scene_queries, std=0.02)
        resampler_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=heads, dim_feedforward=feedforward,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.resampler = nn.TransformerDecoder(resampler_layer, num_layers=2)
        self.scene_norm = nn.LayerNorm(hidden_size)
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()
        self.position_embedding = nn.Parameter(torch.zeros(max_length, hidden_size))
        nn.init.normal_(self.position_embedding, std=0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=heads, dim_feedforward=feedforward,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def scene_tokens(
        self,
        object_carrier: Tensor,
        map_carrier: Tensor,
        state_token: Tensor,
        trajectory: Tensor,
    ) -> Tensor:
        trajectory_tokens = self.trajectory_projection(trajectory.float())
        trajectory_tokens = trajectory_tokens + self.trajectory_position[None]
        memory = torch.cat(
            [
                self.object_projection(object_carrier),
                self.state_projection(state_token.float()),
                self.map_projection(map_carrier),
                trajectory_tokens,
            ],
            dim=1,
        )
        queries = self.scene_queries[None].expand(memory.size(0), -1, -1)
        return self.scene_norm(self.resampler(queries.to(memory.dtype), memory))

    def forward(
        self,
        scene_tokens: Tensor,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        length = input_ids.size(1)
        if length > self.max_length:
            raise ValueError(f"language sequence {length} exceeds {self.max_length}")
        target = self.token_embedding(input_ids) + self.position_embedding[None, :length]
        causal_mask = torch.triu(
            torch.ones(length, length, device=input_ids.device, dtype=torch.bool), diagonal=1
        )
        hidden = self.decoder(
            target,
            scene_tokens,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=(~attention_mask.bool()) if attention_mask is not None else None,
        )
        return self.lm_head(self.output_norm(hidden))

    @torch.inference_mode()
    def generate(
        self,
        scene_tokens: Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: Optional[int] = None,
    ) -> Tensor:
        limit = min(int(max_new_tokens or self.max_length - 1), self.max_length - 1)
        tokens = torch.full(
            (scene_tokens.size(0), 1), int(bos_id), dtype=torch.long, device=scene_tokens.device
        )
        finished = torch.zeros(scene_tokens.size(0), dtype=torch.bool, device=scene_tokens.device)
        for _ in range(limit):
            logits = self(scene_tokens, tokens)
            next_token = logits[:, -1].argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, eos_id), next_token)
            tokens = torch.cat([tokens, next_token[:, None]], dim=1)
            finished |= next_token.eq(eos_id)
            if finished.all():
                break
        return tokens[:, 1:]


class RTNusceneStudent(nn.Module):
    """Three-frame, six-camera trajectory student with typed scene carriers."""

    def __init__(
        self,
        vision_model: nn.Module,
        teacher_seed_path: str = "",
        allow_random_seeds: bool = False,
        carrier_hidden_size: int = 256,
        carrier_layers: int = 2,
        carrier_heads: int = 8,
        carrier_feedforward: int = 1024,
        planner_hidden_size: int = 512,
        planner_layers: int = 4,
        planner_heads: int = 8,
        planner_feedforward: int = 2048,
        future_waypoints: int = 6,
        depth_bins: int = 64,
        language_vocab_size: int = 0,
        language_hidden_size: int = 512,
        language_layers: int = 6,
        language_heads: int = 8,
        language_feedforward: int = 2048,
        language_scene_queries: int = 32,
        language_max_length: int = 192,
    ):
        super().__init__()
        if future_waypoints != 6:
            raise ValueError("nuScenes evaluation requires six 0.5-second waypoints")
        self.vision_model = vision_model
        self.grid_hw = (int(vision_model.target_h), int(vision_model.target_w))
        if self.grid_hw != (6, 6):
            raise ValueError("student visual grid must be 6x6")
        object_seed, map_seed = _load_carrier_seeds(
            teacher_seed_path, 256, carrier_hidden_size, allow_random_seeds
        )
        self.position_encoder = PETRPositionEncoder(carrier_hidden_size, depth_bins)
        self.camera_embedding = nn.Parameter(torch.zeros(1, 1, 6, 1, carrier_hidden_size))
        self.time_embedding = nn.Parameter(torch.zeros(1, 3, 1, 1, carrier_hidden_size))
        nn.init.normal_(self.camera_embedding, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)
        self.object_decoder = CarrierDecoder(
            object_seed, carrier_hidden_size, carrier_layers, carrier_heads, carrier_feedforward
        )
        self.map_decoder = CarrierDecoder(
            map_seed, carrier_hidden_size, carrier_layers, carrier_heads, carrier_feedforward
        )
        self.object_to_planner = nn.Linear(carrier_hidden_size, planner_hidden_size)
        self.map_to_planner = nn.Linear(carrier_hidden_size, planner_hidden_size)
        self.state_encoder = EgoStateEncoder()
        self.horizon_embedding = nn.Parameter(torch.zeros(6, planner_hidden_size))
        nn.init.normal_(self.horizon_embedding, std=0.02)
        self.horizon_time_mlp = nn.Sequential(
            nn.Linear(1, planner_hidden_size),
            nn.SiLU(),
            nn.Linear(planner_hidden_size, planner_hidden_size),
        )
        self.register_buffer(
            "horizon_seconds", torch.arange(1, 7, dtype=torch.float32) * 0.5,
            persistent=False,
        )
        planner_layer = nn.TransformerDecoderLayer(
            d_model=planner_hidden_size,
            nhead=planner_heads,
            dim_feedforward=planner_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.planner = nn.TransformerDecoder(planner_layer, num_layers=planner_layers)
        self.planner_norm = nn.LayerNorm(planner_hidden_size)
        self.delta_head = nn.Linear(planner_hidden_size, 2)
        native_dim = int(vision_model.vision_tower.vision_dim)
        self.vision_teacher_projector = nn.Linear(native_dim, 1024)
        self.explanation_head = (
            DrivingExplanationHead(
                vocab_size=language_vocab_size,
                hidden_size=language_hidden_size,
                layers=language_layers,
                heads=language_heads,
                feedforward=language_feedforward,
                scene_queries=language_scene_queries,
                max_length=language_max_length,
                carrier_hidden_size=carrier_hidden_size,
            )
            if language_vocab_size > 0 else None
        )

    def _decode(
        self,
        projected: Tensor,
        native: Tensor,
        batch: Dict[str, Tensor],
        image_hw: Tuple[int, int],
    ) -> Dict[str, Tensor]:
        positions = self.position_encoder(
            batch["intrinsics"],
            batch["extrinsics"],
            batch["history_to_current"],
            image_hw=image_hw,
            grid_hw=self.grid_hw,
        )
        memory_grid = projected + positions.to(projected.dtype)
        memory_grid = memory_grid + self.camera_embedding.to(projected.dtype)
        memory_grid = memory_grid + self.time_embedding.to(projected.dtype)
        memory = memory_grid.flatten(1, 3)
        valid = batch["history_valid_mask"].bool()
        memory_padding_mask = (~valid[:, :, None, None]).expand(
            -1, -1, 6, self.grid_hw[0] * self.grid_hw[1]
        ).reshape(projected.size(0), -1)

        object_carrier = self.object_decoder(memory, memory_padding_mask)
        map_carrier = self.map_decoder(memory, memory_padding_mask)
        state_token, state_teacher = self.state_encoder(batch["state"])
        context = torch.cat(
            [
                self.object_to_planner(object_carrier),
                state_token.to(object_carrier.dtype),
                self.map_to_planner(map_carrier),
            ],
            dim=1,
        )
        horizons = self.horizon_embedding[None].expand(projected.size(0), -1, -1)
        time_features = self.horizon_time_mlp(
            self.horizon_seconds[:, None].to(dtype=horizons.dtype)
        )
        horizons = horizons + time_features[None]
        causal_mask = torch.triu(
            torch.ones(6, 6, device=projected.device, dtype=torch.bool), diagonal=1
        )
        planned = self.planner(horizons, context, tgt_mask=causal_mask)
        deltas = self.delta_head(self.planner_norm(planned))
        trajectory = deltas.cumsum(dim=1)
        return {
            "trajectory": trajectory,
            "trajectory_deltas": deltas,
            "object_carrier": object_carrier,
            "map_carrier": map_carrier,
            "state_teacher": state_teacher,
            "state_token": state_token,
            "vision_teacher": self.vision_teacher_projector(native[:, -1]),
        }

    def forward(
        self, batch: Dict[str, Tensor], language_input_ids: Optional[Tensor] = None,
        language_attention_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        images = batch["images"]
        if images.ndim != 6 or tuple(images.shape[1:3]) != (3, 6):
            raise ValueError(f"student images must be [B,3,6,C,H,W], got {tuple(images.shape)}")
        projected, native = self.vision_model.forward_grid(images)
        output = self._decode(projected, native, batch, tuple(images.shape[-2:]))
        if language_input_ids is not None:
            if self.explanation_head is None:
                raise RuntimeError("student has no driving-explanation head")
            scene = self.explanation_head.scene_tokens(
                output["object_carrier"], output["map_carrier"],
                output["state_token"], output["trajectory"],
            )
            output["language_scene_tokens"] = scene
            output["language_logits"] = self.explanation_head(
                scene, language_input_ids, language_attention_mask
            )
        return output

    @torch.inference_mode()
    def generate_explanation(
        self, batch: Dict[str, Tensor], bos_id: int, eos_id: int,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[Dict[str, Tensor], Tensor]:
        if self.explanation_head is None:
            raise RuntimeError("student has no driving-explanation head")
        output = self(batch)
        scene = self.explanation_head.scene_tokens(
            output["object_carrier"], output["map_carrier"],
            output["state_token"], output["trajectory"],
        )
        return output, self.explanation_head.generate(
            scene, bos_id=bos_id, eos_id=eos_id, max_new_tokens=max_new_tokens
        )

    @torch.inference_mode()
    def forward_stream(
        self,
        current: Dict[str, Any],
        cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
        """Encode one current frame and reuse at most two preceding feature grids.

        Camera positional embeddings are recomputed after every ego motion;
        cached tensors contain visual features and their original calibration,
        never stale current-ego positional encodings.
        """
        images = current["images"]
        if images.ndim != 5 or images.size(1) != 6:
            raise ValueError("stream images must be [B,6,C,H,W]")
        scene_token = current.get("scene_token")
        if cache is None or cache.get("scene_token") != scene_token:
            cache = {"scene_token": scene_token, "entries": []}
        projected, native = self.vision_model.forward_grid(images[:, None])
        entry = {
            "projected": projected,
            "native": native,
            "intrinsics": current["intrinsics"][:, None],
            "extrinsics": current["extrinsics"][:, None],
            "ego_pose": current["ego_pose"][:, None],
        }
        actual_entries = list(cache["entries"][-2:]) + [entry]
        entries = list(actual_entries)
        valid = [True] * len(actual_entries)
        while len(entries) < 3:
            entries.insert(0, entries[0])
            valid.insert(0, False)
        current_pose = current["ego_pose"].float()
        current_pose_inv = torch.linalg.inv(current_pose)
        ego_poses = torch.cat([item["ego_pose"] for item in entries], dim=1)
        history_to_current = current_pose_inv[:, None] @ ego_poses
        temporal = {
            "intrinsics": torch.cat([item["intrinsics"] for item in entries], dim=1),
            "extrinsics": torch.cat([item["extrinsics"] for item in entries], dim=1),
            "history_to_current": history_to_current,
            "history_valid_mask": torch.as_tensor(
                valid, device=images.device, dtype=torch.bool
            )[None].expand(images.size(0), -1),
            "state": current["state"],
        }
        output = self._decode(
            torch.cat([item["projected"] for item in entries], dim=1),
            torch.cat([item["native"] for item in entries], dim=1),
            temporal,
            tuple(images.shape[-2:]),
        )
        cache = {
            "scene_token": scene_token,
            "entries": [
                {key: value.detach() for key, value in item.items()}
                for item in actual_entries[-2:]
            ],
        }
        return output, cache


class OmniDriveDistillModel(pl.LightningModule):
    def __init__(
        self,
        vision_model: nn.Module,
        teacher_seed_path: str = "",
        allow_random_seeds: bool = False,
        lr: float = 3e-5,
        vision_lr: Optional[float] = 3e-5,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.999),
        pct_start: float = 0.05,
        gt_trajectory_weight: float = 1.0,
        teacher_trajectory_weight: float = 1.0,
        carrier_weight: float = 1.0,
        state_weight: float = 1.0,
        vision_weight: float = 1.0,
        strict_teacher_targets: bool = True,
        waypoint_ramp_fraction: float = 0.05,
        student_ckpt: str = "",
        **student_kwargs: Any,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["vision_model"])
        self.student = RTNusceneStudent(
            vision_model=vision_model,
            teacher_seed_path=teacher_seed_path,
            allow_random_seeds=allow_random_seeds,
            **student_kwargs,
        )
        self.lr = float(lr)
        self.vision_lr = float(vision_lr if vision_lr is not None else lr)
        self.weight_decay = float(weight_decay)
        self.betas = betas
        self.pct_start = float(pct_start)
        self.loss_weights = {
            "gt": float(gt_trajectory_weight),
            "waypoint": float(teacher_trajectory_weight),
            "carrier": float(carrier_weight),
            "state": float(state_weight),
            "vision": float(vision_weight),
        }
        self.waypoint_ramp_fraction = float(waypoint_ramp_fraction)
        self.strict_teacher_targets = bool(strict_teacher_targets)
        if student_ckpt:
            self._load_student_checkpoint(student_ckpt)

    def _load_student_checkpoint(self, path: str) -> None:
        value = torch.load(path, map_location="cpu")
        state = value.get("state_dict", value)
        if any(key.startswith("student.") for key in state):
            state = {
                key[len("student."):]: tensor
                for key, tensor in state.items()
                if key.startswith("student.")
            }
        self.student.load_state_dict(state, strict=False)

    def forward(self, student: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return self.student(student)

    def _waypoint_ramp(self) -> float:
        trainer = getattr(self, "trainer", None)
        total = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        if total <= 0 or self.waypoint_ramp_fraction <= 0:
            return 1.0
        warmup = max(1, int(total * self.waypoint_ramp_fraction))
        return min(1.0, float(self.global_step + 1) / warmup)

    def compute_losses(
        self, output: Dict[str, Tensor], batch: Dict[str, Any]
    ) -> Dict[str, Tensor]:
        labels = batch["labels"]
        losses = {
            "gt": _masked_smooth_l1(
                output["trajectory"], labels["trajectory"], labels["future_mask"]
            )
        }
        teacher = batch.get("teacher")
        zero = output["trajectory"].sum() * 0.0
        enforce = self.strict_teacher_targets and self.training
        if teacher is None:
            if enforce and any(self.loss_weights[key] > 0 for key in ("waypoint", "carrier", "state", "vision")):
                raise ValueError("Enabled KD losses require teacher targets; refusing zero-loss fallback")
            losses.update(waypoint=zero, carrier=zero, state=zero, vision=zero)
            return losses
        if enforce and self.loss_weights["waypoint"] > 0 and not bool(teacher["teacher_trajectory_mask"].all()):
            raise ValueError("Trajectory KD requires valid six-point teacher plans for every training sample")
        losses["waypoint"] = (_masked_smooth_l1(
            output["trajectory"],
            teacher["teacher_trajectory"],
            teacher["teacher_trajectory_mask"],
        ) if self.loss_weights["waypoint"] > 0 else zero)
        losses["carrier"] = (_normalized_mse(
            output["object_carrier"], teacher["object_carrier"]
        ) + _normalized_mse(output["map_carrier"], teacher["map_carrier"])
            if self.loss_weights["carrier"] > 0 else zero)
        losses["state"] = (_normalized_mse(
            output["state_teacher"], teacher["state_token"]
        ) if self.loss_weights["state"] > 0 else zero)
        teacher_visual = teacher.get("teacher_visual")
        if enforce and self.loss_weights["vision"] > 0 and not torch.is_tensor(teacher_visual):
            raise ValueError("Visual KD enabled but teacher_visual is absent")
        losses["vision"] = (
            _normalized_mse(output["vision_teacher"], teacher_visual)
            if self.loss_weights["vision"] > 0 and torch.is_tensor(teacher_visual)
            else zero
        )
        return losses

    def _shared_step(self, batch: Dict[str, Any], stage: str) -> Tensor:
        output = self(batch["student"])
        losses = self.compute_losses(output, batch)
        weights = dict(self.loss_weights)
        weights["waypoint"] *= self._waypoint_ramp()
        total = sum(weights[name] * value for name, value in losses.items())
        if stage == "train" and self.strict_teacher_targets:
            for name, value in losses.items():
                if weights[name] > 0 and not bool(torch.isfinite(value)):
                    raise ValueError("Non-finite enabled driving loss: " + name)
            if not getattr(self, "_reported_strict_losses", False):
                print("[driving-ablation] first train losses=" + str(
                    {name: float(value.detach()) for name, value in losses.items()}
                ) + "; effective weights=" + str(weights), flush=True)
                self._reported_strict_losses = True
        batch_size = output["trajectory"].size(0)
        self.log(f"{stage}/loss", total, prog_bar=True, batch_size=batch_size, sync_dist=True)
        for name, value in losses.items():
            self.log(f"{stage}/{name}", value, batch_size=batch_size, sync_dist=True)
        errors = torch.linalg.vector_norm(
            output["trajectory"].float() - batch["labels"]["trajectory"].float(), dim=-1
        )
        mask = batch["labels"]["future_mask"].bool()
        for index, seconds in enumerate((0.5, 1.0, 1.5, 2.0, 2.5, 3.0)):
            valid = mask[:, index]
            metric = errors[valid, index].mean() if valid.any() else errors.sum() * 0.0
            self.log(f"{stage}/l2_{seconds:g}s", metric, batch_size=batch_size, sync_dist=True)
        return total

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        vision_params = list(self.student.vision_model.parameters())
        vision_ids = {id(parameter) for parameter in vision_params}
        other_params = [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in vision_ids
        ]
        groups = [
            {"params": other_params, "lr": self.lr},
            {"params": [p for p in vision_params if p.requires_grad], "lr": self.vision_lr},
        ]
        optimizer = torch.optim.AdamW(
            groups, weight_decay=self.weight_decay, betas=self.betas
        )
        total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
        if total_steps <= 1:
            return optimizer
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.lr, self.vision_lr],
            total_steps=total_steps,
            pct_start=self.pct_start,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class NuScenesLanguageModel(pl.LightningModule):
    """Stage-two training: frozen trajectory student plus a new language head."""

    def __init__(
        self,
        vision_model: nn.Module,
        stage1_ckpt: str,
        language_vocab_size: int,
        teacher_seed_path: str = "",
        allow_random_seeds: bool = False,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        warmup_fraction: float = 0.05,
        language_ce_weight: float = 1.0,
        language_kl_weight: float = 0.1,
        language_kl_temperature: float = 1.0,
        language_kl_warmup_fraction: float = 0.1,
        language_kl_total_epochs: int = 0,
        language_kl_completed_epochs: int = 0,
        **student_kwargs: Any,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["vision_model"])
        if not stage1_ckpt:
            raise ValueError("stage1_ckpt is required")
        self.student = RTNusceneStudent(
            vision_model=vision_model,
            teacher_seed_path=teacher_seed_path,
            allow_random_seeds=allow_random_seeds,
            language_vocab_size=language_vocab_size,
            **student_kwargs,
        )
        self._load_stage1(stage1_ckpt)
        for name, parameter in self.student.named_parameters():
            parameter.requires_grad = name.startswith("explanation_head.")
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.betas = betas
        self.warmup_fraction = float(warmup_fraction)
        self.language_ce_weight = float(language_ce_weight)
        self.language_kl_weight = float(language_kl_weight)
        self.language_kl_temperature = float(language_kl_temperature)
        self.language_kl_warmup_fraction = float(language_kl_warmup_fraction)
        self.language_kl_total_epochs = int(language_kl_total_epochs)
        self.language_kl_completed_epochs = int(language_kl_completed_epochs)
        if not 0 <= self.language_kl_warmup_fraction <= 1:
            raise ValueError("language_kl_warmup_fraction must be in [0,1]")
        if self.language_kl_temperature != 1.0:
            raise ValueError(
                "sparse residual-bucket KL currently requires language_kl_temperature=1.0"
            )

    @staticmethod
    def kl_warmup_scale(step, round_steps, round_epochs, total_epochs, completed_epochs, fraction):
        """Ramp once across the language phase, including refreshed rounds."""
        if not fraction or not round_steps:
            return 1.0
        steps_per_epoch = round_steps / max(1, round_epochs)
        phase_steps = steps_per_epoch * (total_epochs or round_epochs)
        ramp_steps = max(1, int(phase_steps * fraction))
        phase_step = steps_per_epoch * completed_epochs + step + 1
        return min(1.0, phase_step / ramp_steps)

    @staticmethod
    def _sparse_kl(
        student_logits: Tensor,
        topk_indices: Tensor,
        teacher_topk_log_probs: Tensor,
        teacher_other_log_prob: Tensor,
        mask: Tensor,
        temperature: float,
    ) -> Tensor:
        """KL over cached teacher top-k tokens plus one residual-vocabulary bucket."""
        scaled = student_logits.float() / temperature
        student_log_probs = F.log_softmax(scaled, dim=-1)
        student_topk_log_probs = student_log_probs.gather(-1, topk_indices.long())
        student_topk_probs = student_topk_log_probs.exp().sum(-1).clamp(max=1.0 - 1e-7)
        student_other_log_prob = torch.log1p(-student_topk_probs)

        teacher_topk_log_probs = teacher_topk_log_probs.float()
        teacher_topk_probs = teacher_topk_log_probs.exp()
        teacher_other_log_prob = teacher_other_log_prob.float()
        # Padding has log probability -inf. Mask before arithmetic to avoid
        # 0 * -inf becoming NaN and contaminating all valid positions.
        teacher_topk_log_probs = teacher_topk_log_probs.masked_fill(~mask[..., None], 0)
        teacher_other_log_prob = teacher_other_log_prob.masked_fill(~mask, 0)
        teacher_topk_probs = teacher_topk_probs.masked_fill(~mask[..., None], 0)
        teacher_other_prob = teacher_other_log_prob.exp()
        token_kl = (
            teacher_topk_probs
            * (teacher_topk_log_probs - student_topk_log_probs)
        ).sum(-1)
        token_kl = token_kl + teacher_other_prob * (
            teacher_other_log_prob - student_other_log_prob
        )
        valid = mask.float()
        return temperature * temperature * (token_kl * valid).sum() / valid.sum().clamp_min(1)

    def _load_stage1(self, path: str) -> None:
        value = torch.load(path, map_location="cpu")
        state = value.get("state_dict", value)
        if any(key.startswith("student.") for key in state):
            state = {
                key[len("student."):]: tensor
                for key, tensor in state.items() if key.startswith("student.")
            }
        # Stage one does not train language.  Never import its randomly
        # initialized explanation head, especially when switching vocabularies.
        state = {
            key: tensor for key, tensor in state.items()
            if not key.startswith("explanation_head.")
        }
        missing, unexpected = self.student.load_state_dict(state, strict=False)
        non_language_missing = [key for key in missing if not key.startswith("explanation_head.")]
        if non_language_missing or unexpected:
            raise RuntimeError(
                f"stage-one checkpoint mismatch: missing={non_language_missing[:8]}, "
                f"unexpected={unexpected[:8]}"
            )

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep every frozen dropout/batch-norm layer deterministic in stage two.
        for name, module in self.student.named_children():
            if name != "explanation_head":
                module.eval()
        if self.student.explanation_head is not None:
            self.student.explanation_head.train(mode)
        return self

    def on_train_epoch_start(self) -> None:
        self.train(True)

    def forward(
        self, student: Dict[str, Tensor], input_ids: Tensor, attention_mask: Tensor
    ) -> Dict[str, Tensor]:
        return self.student(student, input_ids, attention_mask)

    def _shared_step(self, batch: Dict[str, Any], stage: str) -> Tensor:
        language = batch.get("language")
        if language is None:
            raise RuntimeError("language batch is missing")
        output = self(batch["student"], language["input_ids"], language["attention_mask"])
        logits = output["language_logits"]
        ce_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            language["labels"].reshape(-1),
            ignore_index=-100,
        )
        kl_loss = logits.sum() * 0.0
        language_teacher = batch.get("language_teacher")
        if self.language_kl_weight:
            if language_teacher is None:
                raise RuntimeError(
                    "language_kl_weight is non-zero but language teacher cache is missing"
                )
            teacher_logits = self.student.explanation_head(
                output["language_scene_tokens"],
                language_teacher["input_ids"],
                language_teacher["attention_mask"],
            )
            kl_loss = self._sparse_kl(
                teacher_logits,
                language_teacher["topk_indices"],
                language_teacher["topk_log_probs"],
                language_teacher["other_log_prob"],
                language_teacher["attention_mask"],
                self.language_kl_temperature,
            )
        kl_weight = self.language_kl_weight
        trainer = getattr(self, "_trainer", None)
        total_steps = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        if stage == "train" and total_steps and self.language_kl_warmup_fraction:
            kl_weight *= self.kl_warmup_scale(
                self.global_step, total_steps, int(trainer.max_epochs),
                self.language_kl_total_epochs, self.language_kl_completed_epochs,
                self.language_kl_warmup_fraction,
            )
        loss = self.language_ce_weight * ce_loss + kl_weight * kl_loss
        batch_size = logits.size(0)
        self.log(f"{stage}/language_loss", loss, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.log(f"{stage}/language_ce", ce_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{stage}/language_kl", kl_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{stage}/language_kl_weight", kl_weight, batch_size=batch_size, sync_dist=True)
        self.log(
            f"{stage}/perplexity", ce_loss.detach().clamp(max=20).exp(),
            batch_size=batch_size, sync_dist=True,
        )
        return loss

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=self.lr, weight_decay=self.weight_decay, betas=self.betas
        )
        total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
        if total_steps <= 0:
            return optimizer
        warmup = max(1, int(total_steps * self.warmup_fraction))

        def schedule(step: int) -> float:
            if step < warmup:
                return float(step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
