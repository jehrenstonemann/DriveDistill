"""Persist student-driven CARLA rollouts in the existing SimLingo dataset layout.

The frozen SimLingo teacher is intentionally not loaded in CARLA. It labels these
student-visited observations during distillation training, which keeps rollouts
fast and guarantees that teacher and student see the same stored observation.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np


def _safe_path_segment(value: object, fallback: str) -> str:
    segment = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return segment or fallback


def _points_as_lists(points: Optional[Sequence[Sequence[float]]]) -> list[list[float]]:
    if points is None:
        return []
    array = np.asarray(points, dtype=np.float64)
    if array.size == 0:
        return []
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.shape[-1] < 2:
        raise ValueError(f"Expected points with at least two coordinates, got shape {array.shape}.")
    return array.reshape(-1, array.shape[-1])[:, :2].tolist()


class ClosedLoopRolloutRecorder:
    """Writes a student rollout and scores states by prediction-to-execution error."""

    def __init__(
        self,
        data_root: str | Path,
        run_id: str,
        route_id: str,
        town: str = "TownOnPolicy",
        priority_scale: float = 2.0,
        recovery_horizon: int = 10,
        image_writer: Optional[Callable[[Path, np.ndarray], None]] = None,
    ) -> None:
        if recovery_horizon < 1:
            raise ValueError("recovery_horizon must be positive.")

        town_name = _safe_path_segment(town, "TownOnPolicy")
        if not town_name.startswith("Town"):
            town_name = f"Town{town_name}"
        run_name = _safe_path_segment(run_id, "default")
        route_name = _safe_path_segment(route_id, "route")

        self.route_dir = Path(data_root) / "data" / "simlingo" / "on_policy" / run_name / "rollouts" / f"{town_name}_{route_name}"
        self.rgb_dir = self.route_dir / "rgb"
        self.measurements_dir = self.route_dir / "measurements"
        if self.route_dir.exists():
            shutil.rmtree(self.route_dir)
        self.rgb_dir.mkdir(parents=True, exist_ok=True)
        self.measurements_dir.mkdir(parents=True, exist_ok=True)

        self.priority_scale = max(float(priority_scale), 0.0)
        self.recovery_horizon = recovery_horizon
        self.image_writer = image_writer or self._write_jpeg
        self._records: list[dict[str, Any]] = []
        self._finalized = False
        self._summary: Optional[dict[str, float | int]] = None

    @staticmethod
    def _ego_matrix(position: Sequence[float], yaw: float) -> list[list[float]]:
        x, y = float(position[0]), float(position[1])
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        return [
            [float(cos_yaw), float(-sin_yaw), 0.0, x],
            [float(sin_yaw), float(cos_yaw), 0.0, y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def _write_jpeg(path: Path, image_bgr: np.ndarray) -> None:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required to write on-policy rollout images.") from error
        if not cv2.imwrite(str(path), image_bgr):
            raise OSError(f"Failed to write rollout image: {path}")

    def record(
        self,
        image_bgr: np.ndarray,
        position: Sequence[float],
        yaw: float,
        speed: float,
        target_points: Sequence[Sequence[float]],
        route: Sequence[Sequence[float]],
        command: int,
        next_command: int,
        student_speed_waypoints: Optional[Sequence[Sequence[float]]],
        student_route: Optional[Sequence[Sequence[float]]],
        control: Optional[dict[str, float]] = None,
    ) -> None:
        if self._finalized:
            raise RuntimeError("Cannot record after finalizing a rollout.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"Expected a BGR HWC image, got shape {image_bgr.shape}.")

        frame = len(self._records)
        image_path = self.rgb_dir / f"{frame:04}.jpg"
        self.image_writer(image_path, image_bgr)

        target_point_list = _points_as_lists(target_points)
        if not target_point_list:
            raise ValueError("At least one target point is required.")
        if len(target_point_list) == 1:
            target_point_list.append(target_point_list[0])

        route_points = _points_as_lists(route)
        if not route_points:
            route_points = target_point_list.copy()

        prediction = _points_as_lists(student_speed_waypoints)
        predicted_route = _points_as_lists(student_route)
        position_xy = [float(position[0]), float(position[1])]
        measurement = {
            "pos_global": position_xy,
            "theta": float(yaw),
            "speed": float(speed),
            "target_point": target_point_list[0],
            "target_point_next": target_point_list[1],
            "command": int(command),
            "next_command": int(next_command),
            "route": route_points,
            "route_original": route_points,
            "augmentation_translation": 0.0,
            "augmentation_rotation": 0.0,
            "ego_matrix": self._ego_matrix(position_xy, float(yaw)),
            "on_policy": True,
            "student_speed_waypoints": prediction,
            "student_route": predicted_route,
            "student_control": control or {},
            "on_policy_priority": 1.0,
        }
        measurement_path = self.measurements_dir / f"{frame:04}.json.gz"
        with gzip.open(measurement_path, "wt", encoding="utf-8") as output_file:
            json.dump(measurement, output_file)

        self._records.append(
            {
                "measurement_path": measurement_path,
                "position": np.asarray(position_xy, dtype=np.float64),
                "yaw": float(yaw),
                "prediction": np.asarray(prediction, dtype=np.float64),
            }
        )

    def finalize(self) -> dict[str, float | int]:
        """Annotate hard recovery states after future student poses are available."""
        if self._finalized:
            return self._summary or {"frames": 0, "mean_recovery_error": 0.0}

        errors = np.full(len(self._records), np.nan, dtype=np.float64)
        for index, record in enumerate(self._records):
            prediction = record["prediction"]
            if prediction.size == 0:
                continue
            end = min(index + 1 + self.recovery_horizon, len(self._records))
            future = self._records[index + 1:end]
            horizon = min(len(future), len(prediction))
            if horizon == 0:
                continue

            future_positions = np.stack([item["position"] for item in future[:horizon]])
            displacement = future_positions - record["position"]
            cos_yaw, sin_yaw = np.cos(record["yaw"]), np.sin(record["yaw"])
            world_to_ego = np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]])
            executed_waypoints = displacement @ world_to_ego.T
            errors[index] = np.linalg.norm(prediction[:horizon] - executed_waypoints, axis=1).mean()

        valid_errors = errors[np.isfinite(errors)]
        normalizer = float(np.quantile(valid_errors, 0.9)) if len(valid_errors) else 0.0
        if normalizer <= 1e-6:
            normalizer = 1.0

        for index, record in enumerate(self._records):
            recovery_error = float(errors[index]) if np.isfinite(errors[index]) else 0.0
            priority = 1.0 + self.priority_scale * min(recovery_error / normalizer, 2.0)
            with gzip.open(record["measurement_path"], "rt", encoding="utf-8") as input_file:
                measurement = json.load(input_file)
            measurement["closed_loop_recovery_error"] = recovery_error
            measurement["on_policy_priority"] = priority
            with gzip.open(record["measurement_path"], "wt", encoding="utf-8") as output_file:
                json.dump(measurement, output_file)

        summary = {
            "frames": len(self._records),
            "mean_recovery_error": float(valid_errors.mean()) if len(valid_errors) else 0.0,
        }
        results = {
            "on_policy": True,
            "scores": {"score_composed": 0.0, "score_route": 0.0},
            "num_infractions": 0,
            "infractions": {"min_speed_infractions": [], "outside_route_lanes": []},
            "closed_loop_rollout": summary,
        }
        with gzip.open(self.route_dir / "results.json.gz", "wt", encoding="utf-8") as output_file:
            json.dump(results, output_file)

        self._finalized = True
        self._summary = summary
        return summary
