"""Build a compact training manifest directly from raw nuScenes tables."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import MANIFEST_SCHEMA_VERSION
from .geometry import CAMERA_ORDER, pose_xy_yaw, relative_pose, transform_matrix


def _official_scene_names(version: str, split: str) -> set:
    from nuscenes.utils import splits as nusc_splits

    if version == "v1.0-mini":
        split_name = f"mini_{split}"
    elif version == "v1.0-test":
        split_name = "test"
    else:
        split_name = split
    if not hasattr(nusc_splits, split_name):
        raise ValueError(f"Unknown nuScenes split {split_name!r}")
    return set(getattr(nusc_splits, split_name))


def _ego_pose(nusc, sample: Dict) -> Dict:
    lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    return nusc.get("ego_pose", lidar["ego_pose_token"])


def _future_labels(nusc, sample: Dict, steps: int) -> Dict:
    current_pose = _ego_pose(nusc, sample)
    current_matrix = transform_matrix(current_pose["translation"], current_pose["rotation"])
    trajectory = np.zeros((steps, 2), dtype=np.float32)
    yaws = np.zeros(steps, dtype=np.float32)
    mask = np.zeros(steps, dtype=np.bool_)
    future_tokens: List[str] = [""] * steps

    cursor = sample
    for index in range(steps):
        if not cursor["next"]:
            break
        cursor = nusc.get("sample", cursor["next"])
        future_pose = _ego_pose(nusc, cursor)
        future_matrix = transform_matrix(future_pose["translation"], future_pose["rotation"])
        x, y, yaw = pose_xy_yaw(relative_pose(current_matrix, future_matrix))
        trajectory[index] = (x, y)
        yaws[index] = yaw
        mask[index] = True
        future_tokens[index] = cursor["token"]

    valid = trajectory[mask]
    if len(valid) == 0:
        command = 2
    elif valid[-1, 1] >= 2.0:
        command = 0  # left, matching OmniDrive
    elif valid[-1, 1] <= -2.0:
        command = 1  # right
    else:
        command = 2  # forward
    return {
        "future_trajectory": trajectory.tolist(),
        "future_yaw": yaws.tolist(),
        "future_mask": mask.astype(np.uint8).tolist(),
        "future_tokens": future_tokens,
        "command": command,
    }


class CanBusReader:
    """Reader for the separate nuScenes CAN-bus expansion."""

    def __init__(self, data_root: str):
        self.messages: Dict[str, List[Dict]] = {}
        can_bus_dir = Path(data_root) / "can_bus"
        if not can_bus_dir.is_dir():
            raise FileNotFoundError(
                f"nuScenes CAN-bus expansion not found at {can_bus_dir}; "
                "download can_bus.zip and extract it into the nuScenes data root"
            )
        from nuscenes.can_bus.can_bus_api import NuScenesCanBus

        self.api = NuScenesCanBus(dataroot=data_root)

    def __call__(self, scene_name: str, timestamp: int) -> Optional[np.ndarray]:
        pose_path = Path(self.api.can_dir) / f"{scene_name}_pose.json"
        if not pose_path.is_file():
            return None
        if scene_name not in self.messages:
            self.messages[scene_name] = self.api.get_messages(scene_name, "pose")
        records = self.messages[scene_name]
        if not records:
            raise ValueError(f"empty CAN-bus pose stream for {scene_name}")
        record = records[0]
        for candidate in records:
            if candidate["utime"] > timestamp:
                break
            record = candidate
        record = copy.deepcopy(record)
        values = (
            list(record.get("orientation", [0.0] * 4))
            + list(record.get("accel", [0.0] * 3))
            + list(record.get("rotation_rate", [0.0] * 3))
            + list(record.get("vel", [0.0] * 3))
        )
        if len(values) != 13:
            raise ValueError(f"invalid CAN-bus pose record for {scene_name}")
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite CAN-bus pose record for {scene_name}")
        return values


def _wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2 * np.pi) - np.pi)


def _pose_from_sample_data(nusc, token: str):
    if not token:
        return None
    sample_data = nusc.get("sample_data", token)
    pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    return sample_data, pose


def _raw_pose_can_bus(nusc, sample: Dict) -> np.ndarray:
    """Approximate OmniDrive's 13-D pose CAN vector from raw LiDAR poses.

    nuScenes raw sweeps provide ego poses at a much higher rate than keyframes.
    We use only preceding LIDAR_TOP sample_data records to estimate ego-frame
    velocity, planar acceleration, and yaw rate without future-state leakage.
    """
    current_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    current_pose = nusc.get("ego_pose", current_sd["ego_pose_token"])
    current_matrix = transform_matrix(
        current_pose["translation"],
        current_pose["rotation"],
    )
    current_rotation = current_matrix[:3, :3]
    current_position = current_matrix[:3, 3]
    current_yaw = math.atan2(current_rotation[1, 0], current_rotation[0, 0])

    previous = _pose_from_sample_data(nusc, current_sd["prev"])
    previous_previous = (
        _pose_from_sample_data(nusc, previous[0]["prev"])
        if previous is not None
        else None
    )
    velocity_global = np.zeros(3, dtype=np.float64)
    acceleration_global = np.zeros(3, dtype=np.float64)
    yaw_rate = 0.0

    if previous is not None:
        previous_sd, previous_pose = previous
        current_dt = (current_sd["timestamp"] - previous_sd["timestamp"]) / 1e6
        if current_dt > 0:
            previous_position = np.asarray(previous_pose["translation"], dtype=np.float64)
            velocity_global = (current_position - previous_position) / current_dt
            previous_rotation = transform_matrix(
                (0.0, 0.0, 0.0),
                previous_pose["rotation"],
            )[:3, :3]
            previous_yaw = math.atan2(previous_rotation[1, 0], previous_rotation[0, 0])
            yaw_rate = _wrap_angle(current_yaw - previous_yaw) / current_dt

            if previous_previous is not None:
                previous_previous_sd, previous_previous_pose = previous_previous
                previous_dt = (
                    previous_sd["timestamp"] - previous_previous_sd["timestamp"]
                ) / 1e6
                if previous_dt > 0:
                    previous_previous_position = np.asarray(
                        previous_previous_pose["translation"],
                        dtype=np.float64,
                    )
                    previous_velocity = (
                        previous_position - previous_previous_position
                    ) / previous_dt
                    acceleration_global = (
                        velocity_global - previous_velocity
                    ) / (0.5 * (current_dt + previous_dt))

    velocity_ego = current_rotation.T @ velocity_global
    acceleration_ego = current_rotation.T @ acceleration_global
    # The CAN pose accelerometer includes gravity in its z component.
    acceleration_ego[2] = 9.81
    rotation_rate = np.asarray([0.0, 0.0, yaw_rate], dtype=np.float64)
    values = np.concatenate(
        [
            np.asarray(current_pose["rotation"], dtype=np.float64),
            acceleration_ego,
            rotation_rate,
            velocity_ego,
        ]
    )
    if values.shape != (13,) or not np.isfinite(values).all():
        raise ValueError("failed to derive a finite 13-D CAN-bus pose vector")
    return values.astype(np.float32)


def _camera_record(nusc, sample: Dict, camera: str) -> Dict:
    sample_data = nusc.get("sample_data", sample["data"][camera])
    calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    sensor_to_ego = transform_matrix(calibrated["translation"], calibrated["rotation"])
    ego_to_camera = np.linalg.inv(sensor_to_ego)
    intrinsic = np.eye(4, dtype=np.float64)
    intrinsic[:3, :3] = np.asarray(calibrated["camera_intrinsic"], dtype=np.float64)
    return {
        "filename": sample_data["filename"],
        "timestamp": int(sample_data["timestamp"]),
        "height": int(sample_data["height"]),
        "width": int(sample_data["width"]),
        "intrinsic": intrinsic.astype(np.float32).tolist(),
        "extrinsic": ego_to_camera.astype(np.float32).tolist(),
        "lidar2img": (intrinsic @ ego_to_camera).astype(np.float32).tolist(),
    }


def build_manifest(
    data_root: str,
    output_dir: str,
    version: str = "v1.0-trainval",
    splits: Sequence[str] = ("train", "val"),
    future_steps: int = 6,
) -> Dict[str, int]:
    """Create one JSONL file per official split from raw nuScenes."""
    if future_steps != 6:
        raise ValueError(
            "This OmniDrive/nuScenes pipeline is fixed to six 0.5-second future steps"
        )
    from nuscenes.nuscenes import NuScenes

    data_root = os.path.abspath(data_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    nusc = NuScenes(version=version, dataroot=data_root, verbose=True)
    can_bus = CanBusReader(data_root)
    scene_by_token = {scene["token"]: scene for scene in nusc.scene}
    log_by_token = {log["token"]: log for log in nusc.log}
    counts: Dict[str, int] = {}

    for split in splits:
        allowed = _official_scene_names(version, split)
        path = output / f"{split}.jsonl"
        count = 0
        with path.open("w", encoding="utf-8") as handle:
            for scene in nusc.scene:
                if scene["name"] not in allowed:
                    continue
                location = log_by_token[scene["log_token"]]["location"]
                token = scene["first_sample_token"]
                frame_index = 0
                while token:
                    sample = nusc.get("sample", token)
                    pose = _ego_pose(nusc, sample)
                    ego_to_global = transform_matrix(pose["translation"], pose["rotation"])
                    labels = _future_labels(nusc, sample, future_steps)
                    can_bus_values = can_bus(scene["name"], sample["timestamp"])
                    if can_bus_values is None:
                        # The official expansion omits a small blacklist of scenes.
                        # Derive motion from preceding LiDAR ego poses for those only.
                        can_bus_values = _raw_pose_can_bus(nusc, sample)
                        can_bus_source = "lidar_ego_pose_fallback"
                    else:
                        can_bus_source = "nuscenes_can_bus_expansion"
                    speed = float(np.linalg.norm(can_bus_values[-3:]))
                    record = {
                        "schema_version": MANIFEST_SCHEMA_VERSION,
                        "split": split,
                        "token": sample["token"],
                        "scene_token": sample["scene_token"],
                        "scene_name": scene_by_token[sample["scene_token"]]["name"],
                        "frame_index": frame_index,
                        "timestamp": int(sample["timestamp"]),
                        "prev": sample["prev"],
                        "next": sample["next"],
                        "location": location,
                        "ego_pose": ego_to_global.astype(np.float32).tolist(),
                        "ego_pose_inv": np.linalg.inv(ego_to_global).astype(np.float32).tolist(),
                        "speed": speed,
                        "can_bus": can_bus_values.tolist(),
                        "can_bus_source": can_bus_source,
                        "cameras": {
                            camera: _camera_record(nusc, sample, camera)
                            for camera in CAMERA_ORDER
                        },
                        **labels,
                    }
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                    count += 1
                    frame_index += 1
                    token = sample["next"]
        counts[split] = count

    metadata = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "version": version,
        "future_steps": future_steps,
        "future_interval_sec": 0.5,
        "camera_order": list(CAMERA_ORDER),
        "raw_can_bus_fallback": "preceding_lidar_ego_pose",
        "counts": counts,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return counts


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--future-steps", type=int, default=6)
    args = parser.parse_args(argv)
    counts = build_manifest(
        args.data_root, args.output_dir, args.version, args.splits, args.future_steps
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
