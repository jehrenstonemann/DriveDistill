"""nuScenes open-loop planning metrics, including raw-data collision/map checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from . import MANIFEST_SCHEMA_VERSION
from .geometry import apply_planar_transform, rectangle_corners, tangent_yaws


def _orthonormalize_pose(pose: np.ndarray) -> np.ndarray:
    """Project float32 manifest rotations back onto SO(3)."""
    pose = np.asarray(pose, dtype=np.float64).copy()
    u, _, vh = np.linalg.svd(pose[:3, :3])
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    pose[:3, :3] = rotation
    return pose


def planning_ade(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    horizons: Sequence[int] = (2, 4, 6),
) -> Dict[str, torch.Tensor]:
    """Average displacement error over 1/2/3-second prefixes at 2 Hz."""
    distances = (prediction[..., :2] - target[..., :2]).norm(dim=-1)
    mask = mask.bool()
    output = {}
    for steps in horizons:
        valid = mask[:, :steps]
        per_sample = (distances[:, :steps] * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        complete = valid.all(-1)
        if complete.any():
            value = per_sample[complete].mean()
        else:
            value = distances.new_tensor(float("nan"))
        output[f"l2_{steps // 2}s"] = value
    return output


def load_predictions(path: str) -> Dict[str, np.ndarray]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {item["sample_token"]: item.get("trajectory", item.get("prediction")) for item in raw}
    predictions = {}
    for token, value in raw.items():
        if isinstance(value, dict):
            value = value.get("trajectory", value.get("prediction"))
        array = np.asarray(value, dtype=np.float32)
        predictions[token] = array
    return predictions


class NuScenesPlanningEvaluator:
    """Evaluate predictions using only raw nuScenes tables and maps."""

    EGO_LENGTH = 4.084
    EGO_WIDTH = 1.85
    EGO_CENTER_OFFSET = 0.5 + 0.985793

    def __init__(
        self,
        data_root: str,
        version: str,
        manifest_path: str,
        collision: bool = True,
        boundary: bool = True,
        require_complete: bool = False,
    ):
        from nuscenes.nuscenes import NuScenes

        self.data_root = str(Path(data_root).expanduser().resolve())
        self.nusc = NuScenes(version=version, dataroot=self.data_root, verbose=False)
        self.records = [
            json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        incompatible = next(
            (
                record
                for record in self.records
                if record.get("schema_version") != MANIFEST_SCHEMA_VERSION
            ),
            None,
        )
        if incompatible is not None:
            raise ValueError(
                f"manifest schema_version={incompatible.get('schema_version')}; "
                f"expected {MANIFEST_SCHEMA_VERSION}"
            )
        self.compute_collision = collision
        self.compute_boundary = boundary
        self.require_complete = require_complete
        self.maps: Dict[str, Any] = {}

    def _ego_polygon(self, point: np.ndarray, yaw: float, ego_pose: np.ndarray):
        from shapely.geometry import Polygon

        heading = np.asarray([np.cos(yaw), np.sin(yaw)])
        center = np.asarray(point) + self.EGO_CENTER_OFFSET * heading
        local = rectangle_corners(center, yaw, self.EGO_LENGTH, self.EGO_WIDTH)
        return Polygon(apply_planar_transform(local, ego_pose))

    def _collision_steps(self, record: Dict[str, Any], trajectory: np.ndarray) -> np.ndarray:
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion
        from shapely.geometry import Polygon

        current_pose = _orthonormalize_pose(record["ego_pose"])
        current_translation = current_pose[:3, 3]
        current_rotation = Quaternion(matrix=current_pose[:3, :3])
        deltas = np.diff(np.vstack([np.zeros((1, 2)), trajectory]), axis=0)
        yaws = np.arctan2(deltas[:, 1], deltas[:, 0])
        # Match OmniDrive's collision evaluator: it keeps the ego box
        # unrotated for sub-metre increments.
        yaws[np.linalg.norm(deltas, axis=1) < 1.0] = 0.0
        collision = np.zeros(6, dtype=np.bool_)

        current_sample = self.nusc.get("sample", record["token"])
        tracks = [
            self.nusc.get("sample_annotation", token)
            for token in current_sample["anns"]
        ]
        tracks = [
            annotation
            for annotation in tracks
            if annotation["category_name"].startswith("vehicle.")
        ]

        # OmniDrive rasterizes futures only for agents present in the current
        # frame.  Following annotation chains avoids counting vehicles that
        # enter the scene later and matches that evaluation population.
        for index in range(6):
            point = trajectory[index]
            heading = np.asarray([np.cos(yaws[index]), np.sin(yaws[index])])
            center = point + self.EGO_CENTER_OFFSET * heading
            ego = Polygon(rectangle_corners(center, yaws[index], self.EGO_LENGTH, self.EGO_WIDTH))
            next_tracks = []
            for annotation in tracks:
                if not annotation["next"]:
                    continue
                annotation = self.nusc.get("sample_annotation", annotation["next"])
                next_tracks.append(annotation)
                box = Box(annotation["translation"], annotation["size"], Quaternion(annotation["rotation"]))
                box.translate(-current_translation)
                box.rotate(current_rotation.inverse)
                obstacle = Polygon(
                    rectangle_corners(
                        box.center[:2], box.orientation.yaw_pitch_roll[0], box.wlh[1], box.wlh[0]
                    )
                )
                if ego.intersects(obstacle):
                    collision[index] = True
            tracks = next_tracks
        return collision

    def _map(self, location: str):
        if location not in self.maps:
            from nuscenes.map_expansion.map_api import NuScenesMap

            self.maps[location] = NuScenesMap(dataroot=self.data_root, map_name=location)
        return self.maps[location]

    def _boundary_steps(self, record: Dict[str, Any], trajectory: np.ndarray) -> Optional[np.ndarray]:
        from shapely.ops import unary_union

        ego_pose = _orthonormalize_pose(record["ego_pose"])
        yaws = tangent_yaws(trajectory)
        polygons = [self._ego_polygon(point, yaw, ego_pose) for point, yaw in zip(trajectory, yaws)]
        current = self._ego_polygon(np.zeros(2), 0.0, ego_pose)
        bounds = np.asarray([polygon.bounds for polygon in polygons + [current]])
        patch = (
            float(bounds[:, 0].min() - 2), float(bounds[:, 1].min() - 2),
            float(bounds[:, 2].max() + 2), float(bounds[:, 3].max() + 2),
        )
        nusc_map = self._map(record["location"])
        tokens = nusc_map.get_records_in_patch(
            patch, layer_names=["drivable_area"], mode="intersect"
        )["drivable_area"]
        drivable = []
        for token in tokens:
            area = nusc_map.get("drivable_area", token)
            drivable.extend(nusc_map.extract_polygon(value) for value in area["polygon_tokens"])
        if not drivable:
            return None
        union = unary_union(drivable)
        if not union.covers(current):
            return np.zeros(6, dtype=np.bool_)
        return np.asarray([not union.covers(polygon) for polygon in polygons], dtype=np.bool_)

    def evaluate(self, predictions: Mapping[str, np.ndarray]) -> Dict[str, float]:
        horizons = (2, 4, 6)
        l2_sum = np.zeros(3, dtype=np.float64)
        collision_sum = np.zeros(3, dtype=np.float64)
        boundary_sum = np.zeros(3, dtype=np.float64)
        samples = collision_samples = boundary_samples = 0
        eligible = sum(all(record["future_mask"]) for record in self.records)
        missing = invalid = 0

        for record in self.records:
            token = record["token"]
            if not all(record["future_mask"]):
                continue
            if token not in predictions:
                missing += 1
                continue
            prediction = np.asarray(predictions[token], dtype=np.float64)
            if prediction.shape != (6, 2) or not np.isfinite(prediction).all():
                invalid += 1
                continue
            target = np.asarray(record["future_trajectory"], dtype=np.float64)
            distances = np.linalg.norm(prediction - target, axis=-1)
            l2_sum += np.asarray([distances[:steps].mean() for steps in horizons])
            samples += 1

            if self.compute_collision:
                flags = self._collision_steps(record, prediction)
                gt_flags = self._collision_steps(record, target)
                effective = flags & ~gt_flags
                collision_sum += np.asarray(
                    [effective[:steps].any() for steps in horizons]
                )
                collision_samples += 1
            if self.compute_boundary:
                flags = self._boundary_steps(record, prediction)
                if flags is not None:
                    boundary_sum += np.asarray([flags[:steps].any() for steps in horizons])
                    boundary_samples += 1

        if samples == 0:
            raise ValueError("No full-horizon manifest samples matched the prediction file")
        if self.require_complete and (missing or invalid):
            raise ValueError(
                f"incomplete predictions: eligible={eligible}, missing={missing}, invalid={invalid}"
            )
        result: Dict[str, float] = {
            "samples": float(samples),
            "eligible_samples": float(eligible),
            "missing_predictions": float(missing),
            "invalid_predictions": float(invalid),
            "collision_samples": float(collision_samples),
            "boundary_samples": float(boundary_samples),
            "coverage": float(samples / max(1, eligible)),
        }
        for index, seconds in enumerate((1, 2, 3)):
            result[f"l2_{seconds}s"] = float(l2_sum[index] / samples)
            if collision_samples:
                result[f"plan_obj_box_col_{seconds}s"] = float(
                    collision_sum[index] / collision_samples
                )
            if boundary_samples:
                result[f"plan_boundary_{seconds}s"] = float(
                    boundary_sum[index] / boundary_samples
                )
        return result
