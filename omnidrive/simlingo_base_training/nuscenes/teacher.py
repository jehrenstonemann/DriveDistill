"""Official OmniDrive adapter used only for offline nuScenes cache creation."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from . import TEACHER_CACHE_SCHEMA_VERSION
from .geometry import parse_planning_trajectory


PLANNING_QUESTION = "Please provide the planning trajectory for the ego car without reasons."
LANGUAGE_QUESTION = "What should be your next action and why?"


@contextlib.contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_revision(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@contextlib.contextmanager
def _seeded_torch_rng(seed: int, device: torch.device):
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


class OmniDriveTeacher:
    """Expose OmniDrive's pre-projection carrier context and generated plan."""

    def __init__(
        self,
        repo_path: str,
        config_path: str,
        checkpoint_path: str,
        device: str = "cuda:0",
        vision_pool_hw: Sequence[int] = (6, 6),
        cache_vision: bool = False,
        max_new_tokens: int = 320,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.75,
        generation_seed: int = 0,
    ):
        self.repo_path = Path(repo_path).expanduser().resolve()
        if not (self.repo_path / "projects" / "mmdet3d_plugin").is_dir():
            raise FileNotFoundError(f"not an OmniDrive checkout: {self.repo_path}")
        self.config_path = self._resolve(config_path)
        self.checkpoint_path = self._resolve(checkpoint_path)
        self.device = torch.device(device)
        self.vision_pool_hw = tuple(map(int, vision_pool_hw))
        if self.vision_pool_hw != (6, 6):
            raise ValueError("teacher vision KD grid must be 6x6")
        self.cache_vision = bool(cache_vision)
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.generation_seed = int(generation_seed)
        self.generation_identity = {
            "do_sample": self.do_sample,
            "temperature": self.temperature if self.do_sample else None,
            "top_p": self.top_p if self.do_sample else None,
            "base_seed": self.generation_seed,
            "max_new_tokens": self.max_new_tokens,
        }
        stat = self.checkpoint_path.stat()
        self.cache_identity = {
            "repo_revision": _repo_revision(self.repo_path),
            "config_sha256": _file_sha256(self.config_path),
            "checkpoint_name": self.checkpoint_path.name,
            "checkpoint_size": int(stat.st_size),
            "checkpoint_mtime_ns": int(stat.st_mtime_ns),
            "carrier_interface": "pre_output_projection_v1",
        }
        self.model, self.cfg = self._load_model()
        self.object_head = self.model.pts_bbox_head
        self.map_head = self.model.map_head
        for name, head in (("object", self.object_head), ("map", self.map_head)):
            if int(getattr(head, "num_extra", -1)) != 256:
                raise RuntimeError(f"OmniDrive {name} head must expose 256 carriers")
            if int(getattr(head, "embed_dims", -1)) != 256:
                raise RuntimeError(f"OmniDrive {name} carrier dimension must be 256")
            if getattr(head, "output_projection", None) is None:
                raise RuntimeError(f"OmniDrive {name} head has no output_projection")
            seed = getattr(getattr(head, "query_embedding", None), "weight", None)
            if not torch.is_tensor(seed) or tuple(seed.shape) != (256, 256):
                raise RuntimeError(f"OmniDrive {name} query seed must be [256,256]")
        if getattr(self.object_head, "can_bus_embed", None) is None:
            raise RuntimeError("OmniDrive object head has no can_bus_embed")
        self._captures: Dict[str, list] = {"object": [], "map": [], "state": []}
        self._hooks = [
            self.object_head.output_projection.register_forward_pre_hook(
                lambda _module, inputs: self._capture("object", inputs[0])
            ),
            self.map_head.output_projection.register_forward_pre_hook(
                lambda _module, inputs: self._capture("map", inputs[0])
            ),
            self.object_head.can_bus_embed.register_forward_hook(
                lambda _module, _inputs, output: self._capture("state", output)
            ),
        ]
        self.cache_identity.update(
            object_carrier_tokens=256,
            map_carrier_tokens=256,
            carrier_feature_dim=256,
            state_feature_dim=4096,
            planner_context_tokens=513,
        )
        self.current_scene_token: Optional[str] = None

    def _capture(self, name: str, tensor: torch.Tensor) -> None:
        self._captures[name].append(tensor.detach())

    def carrier_seeds(self) -> Dict[str, Any]:
        return {
            "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
            "teacher_identity": self.cache_identity,
            "object_query_seed": self.object_head.query_embedding.weight.detach().float().cpu(),
            "map_query_seed": self.map_head.query_embedding.weight.detach().float().cpu(),
        }

    def _resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return (candidate if candidate.is_absolute() else self.repo_path / candidate).resolve()

    def _load_model(self):
        if not self.config_path.is_file() or not self.checkpoint_path.is_file():
            raise FileNotFoundError("OmniDrive config or checkpoint is missing")
        sys.path.insert(0, str(self.repo_path))
        try:
            with _working_directory(self.repo_path):
                from mmcv import Config
                from mmcv.runner import load_checkpoint
                from mmdet3d.models import build_model

                importlib.import_module("projects.mmdet3d_plugin")
                cfg = Config.fromfile(str(self.config_path))
                cfg.model.pretrained = None
                cfg.model.train_cfg = None
                model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
                # Released checkpoint uses newer PEFT's base_layer wrapper;
                # the pinned official environment exposes the base weights
                # directly. Otherwise all attention projection base weights
                # are silently skipped by MMCV's non-strict loader.
                revisions = [(r"^module\.", "")]
                if not any(".base_layer." in key for key in model.state_dict()):
                    revisions.append((r"\.base_layer\.", "."))
                load_checkpoint(model, str(self.checkpoint_path), map_location="cpu",
                                revise_keys=revisions)
        except ImportError as exc:
            raise ImportError(
                "run teacher caching inside the official OmniDrive torch/MMCV environment"
            ) from exc
        model.to(self.device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, cfg

    def reset_memory(self) -> None:
        for head in (self.object_head, self.map_head):
            if hasattr(head, "reset_memory"):
                head.reset_memory()

    def _move_data(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        keys = (
            "img", "intrinsics", "extrinsics", "lidar2img", "timestamp",
            "img_timestamp", "ego_pose", "ego_pose_inv", "command", "can_bus",
        )
        return {key: batch[key].to(self.device) for key in keys}

    def _image_metas(self, batch: Dict[str, Any]) -> list:
        batch_size, cameras = batch["img"].shape[:2]
        height, width = batch["img"].shape[-2:]
        return [
            {
                "sample_idx": batch["sample_token"][index],
                "scene_token": batch["scene_token"][index],
                "pad_shape": [(height, width, 3)] * cameras,
                "img_shape": [(height, width, 3)] * cameras,
                "ori_shape": [(900, 1600, 3)] * cameras,
                "vlm_labels": [PLANNING_QUESTION],
            }
            for index in range(batch_size)
        ]

    def _prompt_input_ids(self, location: str, question: str) -> torch.Tensor:
        from projects.mmdet3d_plugin.datasets.utils.constants import DEFAULT_IMAGE_TOKEN
        from projects.mmdet3d_plugin.datasets.utils.data_utils import preprocess

        prompt = f"You are driving in {location.split('-')[0]}. "
        sources = [[
            {"from": "human", "value": DEFAULT_IMAGE_TOKEN + "\n" + prompt + question},
            {"from": "gpt", "value": ""},
        ]]
        input_ids = preprocess(sources, self.model.tokenizer, True, False)["input_ids"]
        if isinstance(input_ids, list):
            input_ids = input_ids[0].unsqueeze(0)
        elif input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        return input_ids.to(self.device)

    def _planning_input_ids(self, location: str) -> torch.Tensor:
        return self._prompt_input_ids(location, PLANNING_QUESTION)

    @torch.inference_mode()
    def score_language(
        self,
        batch: Dict[str, Any],
        response_ids: torch.Tensor,
        topk: int = 64,
        question: str = LANGUAGE_QUESTION,
    ) -> Dict[str, torch.Tensor]:
        """Score a response under OmniDrive and return a sparse next-token policy."""
        if tuple(batch["img"].shape[:2]) != (1, 6):
            raise ValueError("language scoring requires [1,6,C,H,W]")
        scene_token = batch["scene_token"][0]
        if scene_token != self.current_scene_token:
            self.reset_memory()
            self.current_scene_token = scene_token
        response_ids = response_ids.to(self.device).long()
        if response_ids.ndim != 2 or response_ids.size(0) != 1 or response_ids.size(1) < 2:
            raise ValueError("response_ids must be [1,L] with BOS and at least one target")
        for values in self._captures.values():
            values.clear()
        data = self._move_data(batch)
        img_metas = self._image_metas(batch)
        image_features = self.model.extract_img_feat(data["img"])
        data["img_feats"] = image_features
        location = self.model.prepare_location(img_metas, **data)
        positional = self.model.position_embeding(data, location, img_metas)
        _, object_context = self.object_head(img_metas, positional, **data)
        _, map_context = self.map_head(img_metas, positional, **data)
        full_context = torch.cat([object_context, map_context], dim=1)

        prompt = self._prompt_input_ids(batch["location"][0], question)
        # The prompt already establishes the assistant turn.  Drop the response
        # BOS and append only tokens preceding each prediction target.
        prefix = response_ids[:, 1:-1]
        teacher_input = torch.cat([prompt, prefix], dim=1)
        output = self.model.lm_head(
            input_ids=teacher_input,
            images=full_context,
            use_cache=False,
            return_dict=True,
        )
        target_length = response_ids.size(1) - 1
        logits = output.logits[:, -target_length:, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        values, indices = torch.topk(log_probs, min(int(topk), log_probs.size(-1)), dim=-1)
        mass = values.exp().sum(-1).clamp(max=1.0 - 1e-7)
        return {
            "input_ids": response_ids[:, :-1].cpu(),
            "topk_indices": indices.cpu(),
            "topk_log_probs": values.cpu(),
            "other_log_prob": torch.log1p(-mass).cpu(),
        }

    def _sample_seed(self, sample_token: str) -> int:
        payload = f"{self.generation_seed}:{sample_token}".encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)

    @torch.inference_mode()
    def forward_batch_no_planning(
        self,
        batch: Dict[str, Any],
        cache_vision: Optional[bool] = None,
    ) -> list[Dict[str, Any]]:
        """Cache carriers for parallel, independently advancing scene streams."""
        batch_size = int(batch["img"].shape[0])
        if batch["img"].ndim != 5 or batch["img"].shape[1] != 6:
            raise ValueError("teacher images must be [B,6,C,H,W]")
        if not batch_size or any(len(batch[key]) != batch_size for key in (
            "sample_token", "scene_token", "location"
        )):
            raise ValueError("teacher batch metadata does not match image batch size")
        for values in self._captures.values():
            values.clear()

        data = self._move_data(batch)
        img_metas = self._image_metas(batch)
        image_features = self.model.extract_img_feat(data["img"])
        if not torch.is_tensor(image_features) or image_features.ndim != 5:
            raise ValueError("OmniDrive image features must be [B,6,C,H,W]")
        data["img_feats"] = image_features
        location = self.model.prepare_location(img_metas, **data)
        positional = self.model.position_embeding(data, location, img_metas)
        _, object_context = self.object_head(img_metas, positional, **data)
        _, map_context = self.map_head(img_metas, positional, **data)

        for name in ("object", "map", "state"):
            if len(self._captures[name]) != 1:
                raise RuntimeError(f"expected one {name} hook call, got {len(self._captures[name])}")
        object_carrier = self._captures["object"][0]
        map_carrier = self._captures["map"][0]
        state_token = self._captures["state"][0].reshape(batch_size, 1, -1)
        if tuple(object_carrier.shape) != (batch_size, 256, 256):
            raise RuntimeError(f"object carrier shape changed: {tuple(object_carrier.shape)}")
        if tuple(map_carrier.shape) != (batch_size, 256, 256):
            raise RuntimeError(f"map carrier shape changed: {tuple(map_carrier.shape)}")
        if tuple(state_token.shape) != (batch_size, 1, 4096):
            raise RuntimeError(f"state token shape changed: {tuple(state_token.shape)}")
        full_context = torch.cat([object_context, map_context], dim=1)
        if tuple(full_context.shape) != (batch_size, 513, 4096):
            raise RuntimeError(f"planner context shape changed: {tuple(full_context.shape)}")

        pooled = None
        should_cache_vision = self.cache_vision if cache_vision is None else cache_vision
        if should_cache_vision:
            pooled = F.adaptive_avg_pool2d(
                image_features.flatten(0, 1), self.vision_pool_hw
            ).flatten(2).transpose(1, 2).reshape(batch_size, 6, 36, -1)
        trajectory, trajectory_mask = parse_planning_trajectory("", 6, True)
        outputs = []
        for index in range(batch_size):
            sample_seed = self._sample_seed(batch["sample_token"][index])
            output: Dict[str, Any] = {
                "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
                "sample_token": batch["sample_token"][index],
                "scene_token": batch["scene_token"][index],
                "object_carrier": object_carrier[index].half().cpu(),
                "map_carrier": map_carrier[index].half().cpu(),
                "state_token": state_token[index].half().cpu(),
                "teacher_trajectory": torch.from_numpy(trajectory.copy()),
                "teacher_trajectory_mask": torch.from_numpy(trajectory_mask.copy()),
                "planning_text": "",
                "teacher_identity": self.cache_identity,
                "generation": {
                    "enabled": False,
                    **self.generation_identity,
                    "sample_seed": sample_seed,
                },
            }
            if pooled is not None:
                output["teacher_visual"] = pooled[index].half().cpu()
            outputs.append(output)
        return outputs

    @torch.inference_mode()
    def __call__(
        self,
        batch: Dict[str, Any],
        generate_planning: bool = True,
        cache_vision: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if tuple(batch["img"].shape[:2]) != (1, 6):
            raise ValueError("teacher caching requires [1,6,C,H,W]")
        scene_token = batch["scene_token"][0]
        if scene_token != self.current_scene_token:
            self.reset_memory()
            self.current_scene_token = scene_token
        for values in self._captures.values():
            values.clear()

        data = self._move_data(batch)
        img_metas = self._image_metas(batch)
        image_features = self.model.extract_img_feat(data["img"])
        if not torch.is_tensor(image_features) or image_features.ndim != 5:
            raise ValueError("OmniDrive image features must be [B,6,C,H,W]")
        data["img_feats"] = image_features
        location = self.model.prepare_location(img_metas, **data)
        positional = self.model.position_embeding(data, location, img_metas)
        _, object_context = self.object_head(img_metas, positional, **data)
        _, map_context = self.map_head(img_metas, positional, **data)

        for name in ("object", "map", "state"):
            if len(self._captures[name]) != 1:
                raise RuntimeError(
                    f"expected one {name} capture per sample, got {len(self._captures[name])}"
                )
        object_carrier = self._captures["object"][0]
        map_carrier = self._captures["map"][0]
        state_token = self._captures["state"][0]
        if tuple(object_carrier.shape) != (1, 256, 256):
            raise RuntimeError(f"object carrier shape changed: {tuple(object_carrier.shape)}")
        if tuple(map_carrier.shape) != (1, 256, 256):
            raise RuntimeError(f"map carrier shape changed: {tuple(map_carrier.shape)}")
        state_token = state_token.reshape(1, 1, -1)
        if tuple(state_token.shape) != (1, 1, 4096):
            raise RuntimeError(f"state token shape changed: {tuple(state_token.shape)}")
        full_context = torch.cat([object_context, map_context], dim=1)
        if tuple(full_context.shape[1:]) != (513, 4096):
            raise RuntimeError(f"planner context shape changed: {tuple(full_context.shape)}")

        planning_text = ""
        sample_seed = self._sample_seed(batch["sample_token"][0])
        if generate_planning:
            input_ids = self._planning_input_ids(batch["location"][0])
            kwargs = {
                "inputs": input_ids,
                "images": full_context,
                "do_sample": self.do_sample,
                "num_beams": 1,
                "max_new_tokens": self.max_new_tokens,
                "use_cache": True,
            }
            if self.do_sample:
                kwargs.update(temperature=self.temperature, top_p=self.top_p)
            with _seeded_torch_rng(sample_seed, self.device):
                output_ids = self.model.lm_head.generate(**kwargs)
            planning_text = self.model.tokenizer.batch_decode(
                output_ids, skip_special_tokens=True
            )[0]
        trajectory, trajectory_mask = parse_planning_trajectory(planning_text, 6, True)
        output: Dict[str, Any] = {
            "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
            "sample_token": batch["sample_token"][0],
            "scene_token": scene_token,
            "object_carrier": object_carrier[0].half().cpu(),
            "map_carrier": map_carrier[0].half().cpu(),
            "state_token": state_token[0].half().cpu(),
            "teacher_trajectory": torch.from_numpy(trajectory),
            "teacher_trajectory_mask": torch.from_numpy(trajectory_mask),
            "planning_text": planning_text,
            "teacher_identity": self.cache_identity,
            "generation": {
                "enabled": bool(generate_planning),
                **self.generation_identity,
                "sample_seed": sample_seed,
            },
        }
        should_cache_vision = self.cache_vision if cache_vision is None else cache_vision
        if should_cache_vision:
            pooled = F.adaptive_avg_pool2d(
                image_features.flatten(0, 1), self.vision_pool_hw
            ).flatten(2).transpose(1, 2)
            output["teacher_visual"] = pooled.reshape(6, 36, -1).half().cpu()
        return output
