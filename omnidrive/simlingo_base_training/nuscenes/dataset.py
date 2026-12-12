"""Raw nuScenes dataset for OmniDrive-to-RT-VLA distillation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from . import (
    LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    TEACHER_CACHE_SCHEMA_VERSION,
)
from .geometry import CAMERA_ORDER, omnidrive_student_transform
from .language import DrivingExplanationTokenizer, resolve_data_root


OMNIDRIVE_CAN_BUS_DIM = 13
OMNIDRIVE_STATE_DIM = 74
OMNIDRIVE_STATE_HISTORY = 2


def omnidrive_state_vector(
    record: Dict[str, Any], records_by_token: Dict[str, Dict[str, Any]]
) -> np.ndarray:
    """Reconstruct OmniDrive's exact 74-D command/CAN/pose state input."""
    can_bus = np.asarray(record["can_bus"], dtype=np.float32).reshape(-1)
    if can_bus.size != OMNIDRIVE_CAN_BUS_DIM:
        raise ValueError(f"expected 13-D can_bus, got {can_bus.size}")
    current_state = np.concatenate(
        [np.asarray([record["command"]], dtype=np.float32), can_bus]
    )
    history_state = np.zeros((2, 14), dtype=np.float32)
    history_pose = np.zeros((2, 4, 4), dtype=np.float32)
    current_ego_inv = np.asarray(record["ego_pose_inv"], dtype=np.float32)
    cursor = record
    valid_history = 0
    for index in range(2):
        previous_token = cursor.get("prev")
        previous = records_by_token.get(previous_token) if previous_token else None
        if previous is None or previous.get("scene_token") != record.get("scene_token"):
            break
        delta_seconds = (float(cursor["timestamp"]) - float(previous["timestamp"])) / 1e6
        if abs(delta_seconds) >= 2.0:
            break
        previous_can = np.asarray(previous["can_bus"], dtype=np.float32).reshape(-1)
        if previous_can.size != 13:
            raise ValueError(f"expected 13-D historical can_bus, got {previous_can.size}")
        history_state[index] = np.concatenate(
            [np.asarray([previous["command"]], dtype=np.float32), previous_can]
        )
        history_pose[index] = current_ego_inv @ np.asarray(
            previous["ego_pose"], dtype=np.float32
        )
        valid_history += 1
        cursor = previous
    if valid_history == 0:
        history_pose[0] = np.eye(4, dtype=np.float32)
    elif valid_history == 1:
        history_pose[1] = history_pose[0]
    state = np.concatenate(
        [current_state, history_state.reshape(-1), history_pose.reshape(-1)]
    ).astype(np.float32, copy=False)
    if state.shape != (OMNIDRIVE_STATE_DIM,):
        raise AssertionError(f"invalid OmniDrive state shape: {state.shape}")
    return state


class TeacherCache:
    def __init__(self, root: Optional[str]):
        self.root = Path(root).expanduser().resolve() if root else None

    def path_for(self, token: str) -> Optional[Path]:
        return None if self.root is None else self.root / token[:2] / f"{token}.pt"

    def load(self, token: str) -> Optional[Dict[str, Any]]:
        path = self.path_for(token)
        if path is None or not path.is_file():
            return None
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            value = torch.load(path, map_location="cpu")
        if not isinstance(value, dict) or value.get("sample_token") != token:
            raise ValueError(f"invalid teacher cache entry: {path}")
        if value.get("schema_version") != TEACHER_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"teacher cache {path} uses schema {value.get('schema_version')}; "
                f"expected {TEACHER_CACHE_SCHEMA_VERSION}"
            )
        expected = {
            "object_carrier": (256, 256),
            "map_carrier": (256, 256),
            "state_token": (1, 4096),
            "teacher_trajectory": (6, 2),
            "teacher_trajectory_mask": (6,),
        }
        for key, shape in expected.items():
            if not torch.is_tensor(value.get(key)) or tuple(value[key].shape) != shape:
                raise ValueError(f"{path}: {key} must have shape {shape}")
        if "teacher_visual" in value and tuple(value["teacher_visual"].shape) != (6, 36, 1024):
            raise ValueError(f"{path}: teacher_visual must have shape (6,36,1024)")
        return value


class LanguageTeacherCache:
    """Sparse teacher distributions for teacher-forcing or rollout prefixes."""

    SCHEMA_VERSION = LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION

    def __init__(self, root: Optional[str]):
        self.root = Path(root).expanduser().resolve() if root else None

    def load(self, token: str) -> Optional[Dict[str, Any]]:
        if self.root is None:
            return None
        path = self.root / token[:2] / f"{token}.pt"
        if not path.is_file():
            return None
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            value = torch.load(path, map_location="cpu")
        if not isinstance(value, dict) or value.get("sample_token") != token:
            raise ValueError(f"invalid language teacher cache entry: {path}")
        if value.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"unsupported language teacher cache schema: {path}")
        length = int(value["input_ids"].numel())
        for key in ("topk_indices", "topk_log_probs"):
            if not torch.is_tensor(value.get(key)) or value[key].ndim != 2:
                raise ValueError(f"{path}: {key} must be [L,K]")
            if value[key].shape[0] != length:
                raise ValueError(f"{path}: {key} length does not match input_ids")
        if not torch.is_tensor(value.get("other_log_prob")) or tuple(
            value["other_log_prob"].shape
        ) != (length,):
            raise ValueError(f"{path}: other_log_prob must be [L]")
        return value


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed JSON at {path}:{line_number}") from exc
    return records


class NuScenesManifestDataset(Dataset):
    """Read three frames directly from a raw nuScenes tree.

    History never crosses a scene. Missing left history is duplicated only to
    keep tensor shapes static and is masked out before carrier cross-attention.
    """

    def __init__(
        self,
        data_root: str,
        manifest_dir: str,
        split: str,
        student_image_size: Sequence[int] = (224, 224),
        teacher_cache_dir: Optional[str] = None,
        teacher_cache_required: bool = False,
        require_full_future: bool = True,
        history_frames: int = 3,
        language_data_root: Optional[str] = None,
        language_tokenizer_path: Optional[str] = None,
        language_max_length: int = 192,
        language_required: bool = False,
        language_teacher_cache_dir: Optional[str] = None,
        language_teacher_cache_required: bool = False,
        max_samples: int = 0,
        **_: Any,
    ):
        if history_frames != 3:
            raise ValueError("student architecture requires history_frames=3")
        self.data_root = Path(data_root).expanduser().resolve()
        self.manifest_path = Path(manifest_dir).expanduser().resolve() / f"{split}.jsonl"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"missing manifest: {self.manifest_path}")
        self.student_image_size = tuple(map(int, student_image_size))
        self.teacher_cache = TeacherCache(teacher_cache_dir)
        self.teacher_cache_required = bool(teacher_cache_required)
        self.language_root = resolve_data_root(language_data_root) if language_data_root else None
        self.language_tokenizer = (
            DrivingExplanationTokenizer(language_tokenizer_path, language_max_length)
            if language_tokenizer_path else None
        )
        self.language_required = bool(language_required)
        self.language_teacher_cache = LanguageTeacherCache(language_teacher_cache_dir)
        self.language_teacher_cache_required = bool(language_teacher_cache_required)
        if self.language_required and (self.language_root is None or self.language_tokenizer is None):
            raise ValueError("language_data_root and language_tokenizer_path are required")
        records = _read_jsonl(self.manifest_path)
        for record in records:
            if record.get("schema_version") != MANIFEST_SCHEMA_VERSION:
                raise ValueError(
                    f"manifest schema {record.get('schema_version')} != {MANIFEST_SCHEMA_VERSION}; "
                    "regenerate the manifest"
                )
        self.records_by_token = {record["token"]: record for record in records}
        self.records = (
            [record for record in records if all(record["future_mask"])]
            if require_full_future
            else records
        )
        if self.language_required:
            desc_root = self.language_root / "desc" / split
            self.records = [
                record for record in self.records
                if (desc_root / f"{record['token']}.json").is_file()
            ]
        if max_samples:
            self.records = self.records[: int(max_samples)]

    def _language_action(self, token: str) -> Optional[str]:
        if self.language_root is None:
            return None
        path = self.language_root / "desc" / self.manifest_path.stem / f"{token}.json"
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        action = value.get("action", "") if isinstance(value, dict) else ""
        return " ".join(action.split()) if isinstance(action, str) and action.strip() else None

    def __len__(self) -> int:
        return len(self.records)

    def _history(self, current: Dict[str, Any]):
        available = [current]
        cursor = current
        while len(available) < 3:
            token = cursor.get("prev")
            previous = self.records_by_token.get(token) if token else None
            if previous is None or previous.get("scene_token") != current.get("scene_token"):
                break
            available.insert(0, previous)
            cursor = previous
        valid = np.ones(len(available), dtype=np.bool_)
        if len(available) < 3:
            pad = 3 - len(available)
            available = [available[0]] * pad + available
            valid = np.concatenate([np.zeros(pad, dtype=np.bool_), valid])
        return available, valid

    def _load_frame(self, record: Dict[str, Any]):
        images, intrinsics, extrinsics, timestamps = [], [], [], []
        for camera in CAMERA_ORDER:
            camera_record = record["cameras"][camera]
            path = self.data_root / camera_record["filename"]
            if not path.is_file():
                raise FileNotFoundError(f"missing nuScenes image: {path}")
            with Image.open(path) as image:
                transformed, intrinsic = omnidrive_student_transform(
                    image,
                    np.asarray(camera_record["intrinsic"], dtype=np.float32),
                    output_hw=self.student_image_size,
                )
            images.append(transformed)
            intrinsics.append(intrinsic)
            extrinsics.append(np.asarray(camera_record["extrinsic"], dtype=np.float32))
            timestamps.append(float(camera_record["timestamp"]) / 1e6)
        return (
            np.stack(images),
            np.stack(intrinsics),
            np.stack(extrinsics),
            np.asarray(timestamps, dtype=np.float64),
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        current = self.records[index]
        history, history_valid = self._history(current)
        loaded = [self._load_frame(record) for record in history]
        current_ego_inv = np.asarray(current["ego_pose_inv"], dtype=np.float32)
        history_to_current = np.stack(
            [
                current_ego_inv @ np.asarray(record["ego_pose"], dtype=np.float32)
                for record in history
            ]
        )
        teacher = self.teacher_cache.load(current["token"])
        language_text = self._language_action(current["token"])
        language_ids = (
            self.language_tokenizer.encode(language_text)
            if language_text is not None and self.language_tokenizer is not None else None
        )
        language_teacher = self.language_teacher_cache.load(current["token"])
        if self.language_teacher_cache_required and language_teacher is None:
            raise FileNotFoundError(
                f"missing language teacher cache for {current['token']}"
            )
        if self.teacher_cache_required and teacher is None:
            raise FileNotFoundError(
                f"missing teacher cache: {self.teacher_cache.path_for(current['token'])}"
            )
        return {
            "sample_token": current["token"],
            "scene_token": current["scene_token"],
            "scene_name": current["scene_name"],
            "frame_index": int(current["frame_index"]),
            "location": current["location"],
            "timestamp": float(current["timestamp"]) / 1e6,
            "student_images": np.stack([item[0] for item in loaded]),
            "student_intrinsics": np.stack([item[1] for item in loaded]),
            "extrinsics": np.stack([item[2] for item in loaded]),
            "image_timestamps": np.stack([item[3] for item in loaded]),
            "history_to_current": history_to_current,
            "history_valid_mask": history_valid,
            "state": omnidrive_state_vector(current, self.records_by_token),
            "trajectory": np.asarray(current["future_trajectory"], dtype=np.float32),
            "future_mask": np.asarray(current["future_mask"], dtype=np.bool_),
            "future_yaw": np.asarray(current["future_yaw"], dtype=np.float32),
            "teacher": teacher,
            "language_text": language_text,
            "language_ids": language_ids,
            "language_teacher": language_teacher,
        }


def _stack_teacher(entries: List[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    if any(entry is None for entry in entries):
        return None
    keys = set.intersection(*(set(entry) for entry in entries if entry is not None))
    output: Dict[str, Any] = {}
    for key in sorted(keys):
        values = [entry[key] for entry in entries]  # type: ignore[index]
        if all(torch.is_tensor(value) for value in values):
            output[key] = torch.stack(values)
        elif all(isinstance(value, (bool, int, float)) for value in values):
            output[key] = torch.as_tensor(values)
        else:
            output[key] = values
    return output


def collate_nuscenes(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    student = {
        "images": torch.from_numpy(np.stack([s["student_images"] for s in samples])),
        "intrinsics": torch.from_numpy(np.stack([s["student_intrinsics"] for s in samples])).float(),
        "extrinsics": torch.from_numpy(np.stack([s["extrinsics"] for s in samples])).float(),
        "history_to_current": torch.from_numpy(np.stack([s["history_to_current"] for s in samples])).float(),
        "history_valid_mask": torch.from_numpy(np.stack([s["history_valid_mask"] for s in samples])),
        "state": torch.from_numpy(np.stack([s["state"] for s in samples])).float(),
    }
    labels = {
        "trajectory": torch.from_numpy(np.stack([s["trajectory"] for s in samples])).float(),
        "future_mask": torch.from_numpy(np.stack([s["future_mask"] for s in samples])),
    }
    metadata = {
        "sample_token": [s["sample_token"] for s in samples],
        "scene_token": [s["scene_token"] for s in samples],
        "scene_name": [s["scene_name"] for s in samples],
        "frame_index": torch.as_tensor([s["frame_index"] for s in samples]),
        "location": [s["location"] for s in samples],
        "timestamp": torch.as_tensor([s["timestamp"] for s in samples], dtype=torch.float64),
        "image_timestamps": torch.from_numpy(np.stack([s["image_timestamps"] for s in samples])),
        "future_yaw": torch.from_numpy(np.stack([s["future_yaw"] for s in samples])).float(),
        "language_text": [s.get("language_text") for s in samples],
    }
    output = {
        "student": student,
        "labels": labels,
        "teacher": _stack_teacher([s["teacher"] for s in samples]),
        "metadata": metadata,
    }
    sequences = [sample.get("language_ids") for sample in samples]
    if all(sequence is not None for sequence in sequences):
        length = max(len(sequence) for sequence in sequences) - 1
        input_ids = torch.zeros((len(samples), length), dtype=torch.long)
        targets = torch.full((len(samples), length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(samples), length), dtype=torch.bool)
        for index, sequence in enumerate(sequences):
            source = torch.as_tensor(sequence[:-1], dtype=torch.long)
            target = torch.as_tensor(sequence[1:], dtype=torch.long)
            input_ids[index, : source.numel()] = source
            targets[index, : target.numel()] = target
            attention_mask[index, : source.numel()] = True
        output["language"] = {
            "input_ids": input_ids,
            "labels": targets,
            "attention_mask": attention_mask,
        }
    else:
        output["language"] = None
    teacher_entries = [sample.get("language_teacher") for sample in samples]
    if all(entry is not None for entry in teacher_entries):
        max_length = max(int(entry["input_ids"].numel()) for entry in teacher_entries)
        topk = int(teacher_entries[0]["topk_indices"].shape[1])
        input_ids = torch.zeros((len(samples), max_length), dtype=torch.long)
        mask = torch.zeros((len(samples), max_length), dtype=torch.bool)
        indices = torch.zeros((len(samples), max_length, topk), dtype=torch.long)
        log_probs = torch.full((len(samples), max_length, topk), float("-inf"))
        other = torch.full((len(samples), max_length), float("-inf"))
        modes = []
        for index, entry in enumerate(teacher_entries):
            length = int(entry["input_ids"].numel())
            if int(entry["topk_indices"].shape[1]) != topk:
                raise ValueError("language teacher cache top-k differs inside a batch")
            input_ids[index, :length] = entry["input_ids"].long()
            mask[index, :length] = True
            indices[index, :length] = entry["topk_indices"].long()
            log_probs[index, :length] = entry["topk_log_probs"].float()
            other[index, :length] = entry["other_log_prob"].float()
            modes.append(entry.get("mode", "teacher_forcing"))
        output["language_teacher"] = {
            "input_ids": input_ids,
            "attention_mask": mask,
            "topk_indices": indices,
            "topk_log_probs": log_probs,
            "other_log_prob": other,
            "mode": modes,
        }
    else:
        output["language_teacher"] = None
    return output


class NuScenesDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str,
        manifest_dir: str,
        teacher_cache_dir: Optional[str] = None,
        batch_size: int = 8,
        num_workers: int = 8,
        student_image_size: Sequence[int] = (224, 224),
        teacher_cache_required: bool = True,
        require_full_future: bool = True,
        predict_split: str = "val",
        history_frames: int = 3,
        language_data_root: Optional[str] = None,
        language_tokenizer_path: Optional[str] = None,
        language_max_length: int = 192,
        language_required: bool = False,
        language_teacher_cache_dir: Optional[str] = None,
        language_teacher_cache_required: bool = False,
        max_samples: int = 0,
        val_teacher_cache_required: Optional[bool] = None,
        **_: Any,
    ):
        super().__init__()
        self.data_root = data_root
        self.manifest_dir = manifest_dir
        self.teacher_cache_dir = teacher_cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.student_image_size = student_image_size
        self.teacher_cache_required = teacher_cache_required
        self.val_teacher_cache_required = (teacher_cache_required if val_teacher_cache_required is None
                                           else bool(val_teacher_cache_required))
        self.require_full_future = require_full_future
        self.predict_split = predict_split
        self.history_frames = history_frames
        self.language_data_root = language_data_root
        self.language_tokenizer_path = language_tokenizer_path
        self.language_max_length = language_max_length
        self.language_required = language_required
        self.language_teacher_cache_dir = language_teacher_cache_dir
        self.language_teacher_cache_required = language_teacher_cache_required
        self.max_samples = int(max_samples)

    def _dataset(self, split: str, cache_required: bool):
        return NuScenesManifestDataset(
            self.data_root,
            self.manifest_dir,
            split,
            self.student_image_size,
            self.teacher_cache_dir if cache_required else None,
            cache_required,
            self.require_full_future,
            self.history_frames,
            language_data_root=self.language_data_root,
            language_tokenizer_path=self.language_tokenizer_path,
            language_max_length=self.language_max_length,
            language_required=self.language_required,
            language_teacher_cache_dir=self.language_teacher_cache_dir,
            language_teacher_cache_required=self.language_teacher_cache_required,
            max_samples=self.max_samples,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit", "validate"):
            self.train_dataset = self._dataset("train", self.teacher_cache_required)
            self.val_dataset = self._dataset("val", self.val_teacher_cache_required)
        if stage in (None, "predict", "test"):
            self.predict_dataset = self._dataset(self.predict_split, False)

    def _loader(self, dataset, shuffle: bool, drop_last: bool):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=drop_last,
            collate_fn=collate_nuscenes,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, True, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False, False)

    def predict_dataloader(self):
        return self._loader(self.predict_dataset, False, False)
