"""Cache OmniDrive carrier/state/trajectory supervision from raw nuScenes."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from simlingo_base_training.nuscenes import MANIFEST_SCHEMA_VERSION, TEACHER_CACHE_SCHEMA_VERSION
from simlingo_base_training.nuscenes.geometry import CAMERA_ORDER, omnidrive_eval_transform
from simlingo_base_training.nuscenes.teacher import OmniDriveTeacher


def _atomic_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _records(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("schema_version") != MANIFEST_SCHEMA_VERSION:
                raise ValueError(
                    f"{path} has schema {record.get('schema_version')}; regenerate it"
                )
            if all(record["future_mask"]):
                yield record


def _teacher_batch(record: Dict[str, Any], data_root: Path) -> Dict[str, Any]:
    images, intrinsics, extrinsics, lidar2img, timestamps = [], [], [], [], []
    for camera in CAMERA_ORDER:
        item = record["cameras"][camera]
        intrinsic = np.asarray(item["intrinsic"], dtype=np.float32)
        extrinsic = np.asarray(item["extrinsic"], dtype=np.float32)
        with Image.open(data_root / item["filename"]) as image:
            image, intrinsic = omnidrive_eval_transform(image, intrinsic)
        images.append(image)
        intrinsics.append(intrinsic)
        extrinsics.append(extrinsic)
        lidar2img.append(intrinsic @ extrinsic)
        timestamps.append(float(item["timestamp"]) / 1e6)
    return {
        "img": torch.from_numpy(np.stack(images))[None],
        "intrinsics": torch.from_numpy(np.stack(intrinsics))[None],
        "extrinsics": torch.from_numpy(np.stack(extrinsics))[None],
        "lidar2img": torch.from_numpy(np.stack(lidar2img))[None],
        "timestamp": torch.as_tensor([record["timestamp"] / 1e6], dtype=torch.float64),
        "img_timestamp": torch.as_tensor([timestamps], dtype=torch.float64),
        "ego_pose": torch.as_tensor([record["ego_pose"]], dtype=torch.float32),
        "ego_pose_inv": torch.as_tensor([record["ego_pose_inv"]], dtype=torch.float32),
        "command": torch.as_tensor([record["command"]], dtype=torch.long),
        "can_bus": torch.as_tensor([record["can_bus"]], dtype=torch.float32),
        "sample_token": [record["token"]],
        "scene_token": [record["scene_token"]],
        "location": [record["location"]],
    }


def _teacher_batch_many(
    records: Sequence[Dict[str, Any]], data_root: Path
) -> Dict[str, Any]:
    batches = [_teacher_batch(record, data_root) for record in records]
    output: Dict[str, Any] = {}
    for key in batches[0]:
        values = [batch[key] for batch in batches]
        output[key] = torch.cat(values, dim=0) if torch.is_tensor(values[0]) else sum(values, [])
    return output


def _scene_groups(records: Sequence[Dict[str, Any]], batch_size: int):
    scenes: "OrderedDict[str, list[Dict[str, Any]]]" = OrderedDict()
    for record in records:
        scenes.setdefault(record["scene_token"], []).append(record)
    values = list(scenes.values())
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


class _CacheUnpickler(pickle.Unpickler):
    """Legacy torch's allowed globals with stdlib primitive-opcode support."""

    def find_class(self, module, name):
        from torch._weights_only_unpickler import _get_allowed_globals
        key = f"{module}.{name}"
        allowed = _get_allowed_globals()
        if key not in allowed:
            raise pickle.UnpicklingError(f"Unsupported cache global: {key}")
        return allowed[key]


class _CachePickle:
    Unpickler = _CacheUnpickler

    @staticmethod
    def load(stream, **kwargs):
        return _CacheUnpickler(stream, **kwargs).load()


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            value = torch.load(path, map_location="cpu")
        except pickle.UnpicklingError as exc:
            # PyTorch 1.13's restricted VM lacks BINFLOAT (opcode 71), used
            # by recovery temperature/top_p. Keep its global allowlist while
            # letting stdlib pickle decode ordinary numeric metadata.
            if not str(torch.__version__).startswith("1.13.") or "Unsupported operand 71" not in str(exc):
                raise
            # 1.13 torch.load also overwrites an explicit pickle_module when
            # weights_only=False, so use its zip loader with our unpickler.
            with torch.serialization._open_zipfile_reader(str(path)) as archive:
                value = torch.serialization._load(
                    archive, map_location="cpu", pickle_module=_CachePickle,
                    encoding="utf-8")
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _compatible(
    value: Optional[Dict[str, Any]],
    token: str,
    teacher: OmniDriveTeacher,
    require_plan: bool,
    require_vision: bool,
) -> bool:
    if value is None:
        return False
    if value.get("schema_version") != TEACHER_CACHE_SCHEMA_VERSION:
        return False
    if value.get("sample_token") != token or value.get("teacher_identity") != teacher.cache_identity:
        return False
    expected = {
        "object_carrier": (256, 256),
        "map_carrier": (256, 256),
        "state_token": (1, 4096),
        "teacher_trajectory": (6, 2),
        "teacher_trajectory_mask": (6,),
    }
    for key, shape in expected.items():
        if not torch.is_tensor(value.get(key)) or tuple(value[key].shape) != shape:
            return False
    if require_plan:
        generation = value.get("generation", {})
        if not value.get("planning_text") or not generation.get("enabled"):
            return False
        for key, expected_value in teacher.generation_identity.items():
            if generation.get(key) != expected_value:
                return False
    if require_vision and (
        not torch.is_tensor(value.get("teacher_visual"))
        or tuple(value["teacher_visual"].shape) != (6, 36, 1024)
    ):
        return False
    return True


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omnidrive-repo", required=True)
    parser.add_argument("--config", default="projects/configs/OmniDrive/mask_eva_lane_det_vlm.py")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-vision", action="store_true")
    parser.add_argument("--no-generate-planning", action="store_true")
    parser.add_argument(
        "--sample-planning", action="store_true",
        help="Opt into OmniDrive's stochastic sampler; greedy is the reproducible default",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.75)
    parser.add_argument("--generation-seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.sample_planning and args.temperature <= 0:
        parser.error("--temperature must be positive")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0,1]")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.batch_size > 1 and not args.no_generate_planning:
        parser.error("batched caching requires --no-generate-planning")

    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()
    records = list(_records(Path(args.manifest_dir) / f"{args.split}.jsonl"))
    if args.max_samples is not None:
        records = records[: args.max_samples]
    teacher = OmniDriveTeacher(
        args.omnidrive_repo,
        args.config,
        args.checkpoint,
        device=args.device,
        vision_pool_hw=(6, 6),
        cache_vision=args.cache_vision,
        do_sample=args.sample_planning,
        temperature=args.temperature,
        top_p=args.top_p,
        generation_seed=args.generation_seed,
    )
    _atomic_save(teacher.carrier_seeds(), output_root / "teacher_carrier_seeds.pt")

    written = reused = valid_plans = invalid_plans = 0

    def consume(record, fresh):
        nonlocal written, reused, valid_plans, invalid_plans
        path = output_root / record["token"][:2] / f"{record['token']}.pt"
        cached = None if args.overwrite else _load(path)
        compatible = _compatible(
            cached,
            record["token"],
            teacher,
            require_plan=not args.no_generate_planning,
            require_vision=args.cache_vision,
        )
        if compatible:
            output = cached
            reused += 1
        else:
            output = fresh
            _atomic_save(output, path)
            written += 1
        assert output is not None
        if bool(output["teacher_trajectory_mask"].all()):
            valid_plans += 1
        else:
            invalid_plans += 1

    progress = tqdm(total=len(records), desc=f"OmniDrive {args.split}")
    if args.batch_size == 1:
        for record in records:
            fresh = teacher(
                _teacher_batch(record, data_root),
                generate_planning=not args.no_generate_planning,
            )
            consume(record, fresh)
            progress.update(1)
    else:
        for scene_group in _scene_groups(records, args.batch_size):
            teacher.reset_memory()
            teacher.current_scene_token = None
            for frame_index in range(max(map(len, scene_group))):
                active = [frame_index < len(scene) for scene in scene_group]
                frame_records = [
                    scene[frame_index] if is_active else scene[-1]
                    for scene, is_active in zip(scene_group, active)
                ]
                fresh_outputs = teacher.forward_batch_no_planning(
                    _teacher_batch_many(frame_records, data_root)
                )
                for record, output, is_active in zip(frame_records, fresh_outputs, active):
                    if is_active:
                        consume(record, output)
                        progress.update(1)
    progress.close()

    carrier_bytes = 2 * 256 * 256 * 2
    state_bytes = 4096 * 2
    trajectory_bytes = 6 * 2 * 4 + 6
    vision_bytes = 6 * 36 * 1024 * 2 if args.cache_vision else 0
    bytes_per_sample = carrier_bytes + state_bytes + trajectory_bytes + vision_bytes
    metadata = {
        "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
        "split": args.split,
        "samples_seen": len(records),
        "samples_written": written,
        "samples_reused": reused,
        "batch_size": args.batch_size,
        "valid_teacher_plans": valid_plans,
        "invalid_teacher_plans": invalid_plans,
        "vision_cached": args.cache_vision,
        "teacher_identity": teacher.cache_identity,
        "generation": teacher.generation_identity,
        "carrier_seed_file": "teacher_carrier_seeds.pt",
        "tensor_payload_bytes_per_sample": bytes_per_sample,
        "tensor_payload_gib_for_split": len(records) * bytes_per_sample / 1024**3,
    }
    metadata_path = output_root / f"metadata_{args.split}.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    if not args.no_generate_planning and valid_plans == 0:
        raise RuntimeError("OmniDrive produced no parse-valid six-point trajectory")


if __name__ == "__main__":
    main()
