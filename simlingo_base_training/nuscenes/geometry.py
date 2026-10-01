"""Geometry and image transforms shared by the nuScenes pipeline.

Coordinates follow the nuScenes ego convention: x points forward and y points
left.  All future trajectories stored in the manifest are expressed in the
current keyframe's ego frame.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence, Tuple

import numpy as np
from PIL import Image


CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def command_target_point(
    command: int, forward_distance: float = 12.0, lateral_offset: float = 8.0
) -> np.ndarray:
    """Encode a coarse command without exposing the continuous future endpoint."""
    command = int(command)
    if command == 0:  # left
        lateral = lateral_offset
    elif command == 1:  # right
        lateral = -lateral_offset
    elif command == 2:  # forward
        lateral = 0.0
    else:
        raise ValueError(f"Unknown OmniDrive command: {command}")
    return np.asarray([forward_distance, lateral], dtype=np.float32)

_POINT_RE = re.compile(
    r"\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)"
)


def transform_matrix(translation: Sequence[float], rotation: Sequence[float]) -> np.ndarray:
    """Return a 4x4 sensor/ego-to-parent transform from nuScenes records."""
    try:
        from pyquaternion import Quaternion
    except ImportError as exc:  # pragma: no cover - actionable runtime error
        raise ImportError("pyquaternion is required; install nuscenes-devkit") from exc

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Quaternion(rotation).rotation_matrix
    out[:3, 3] = np.asarray(translation, dtype=np.float64)
    return out


def relative_pose(current_ego_to_global: np.ndarray, future_ego_to_global: np.ndarray) -> np.ndarray:
    """Transform a future ego pose into the current ego coordinate frame."""
    return np.linalg.inv(current_ego_to_global) @ future_ego_to_global


def pose_xy_yaw(transform: np.ndarray) -> Tuple[float, float, float]:
    """Extract planar translation and yaw from a homogeneous transform."""
    return (
        float(transform[0, 3]),
        float(transform[1, 3]),
        float(math.atan2(transform[1, 0], transform[0, 0])),
    )


def resize_rgb(image: Image.Image, size_hw: Tuple[int, int]) -> np.ndarray:
    """Resize an RGB image and return CHW uint8."""
    height, width = size_hw
    image = image.convert("RGB").resize((width, height), _BILINEAR)
    return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()


def scale_intrinsic(intrinsic: np.ndarray, source_hw: Tuple[int, int], target_hw: Tuple[int, int]) -> np.ndarray:
    """Scale a 4x4 padded camera intrinsic after direct image resize."""
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    out = np.asarray(intrinsic, dtype=np.float32).copy()
    out[0, :] *= target_w / source_w
    out[1, :] *= target_h / source_h
    out[2, 2] = 1.0
    out[3, 3] = 1.0
    return out


def _omnidrive_view_transform(
    image: Image.Image,
    intrinsic: np.ndarray,
    crop_hw: Tuple[int, int],
    output_hw: Tuple[int, int],
    normalize: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    image = image.convert("RGB")
    source_w, source_h = image.size
    crop_h, crop_w = crop_hw
    output_h, output_w = output_hw

    resize = max(crop_h / source_h, crop_w / source_w)
    resized_w, resized_h = int(source_w * resize), int(source_h * resize)
    image = image.resize((resized_w, resized_h), _BILINEAR)
    crop_left = int(max(0, resized_w - crop_w) / 2)
    crop_top = int(resized_h - crop_h)
    image = image.crop((crop_left, crop_top, crop_left + crop_w, crop_top + crop_h))
    image = image.resize((output_w, output_h), _BILINEAR)

    ida = np.eye(3, dtype=np.float32)
    ida[0, 0] = resize * output_w / crop_w
    ida[1, 1] = resize * output_h / crop_h
    ida[0, 2] = -crop_left * output_w / crop_w
    ida[1, 2] = -crop_top * output_h / crop_h

    intrinsic_out = np.asarray(intrinsic, dtype=np.float32).copy()
    intrinsic_out[:3, :3] = ida @ intrinsic_out[:3, :3]

    if normalize:
        array = np.asarray(image, dtype=np.float32)
        mean = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
        array = (array - mean) / std
    else:
        array = np.asarray(image, dtype=np.uint8)
    array = array.transpose(2, 0, 1).copy()
    return array, intrinsic_out


def omnidrive_eval_transform(
    image: Image.Image,
    intrinsic: np.ndarray,
    crop_hw: Tuple[int, int] = (320, 640),
    output_hw: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce OmniDrive's deterministic normalized test transform."""
    return _omnidrive_view_transform(
        image,
        intrinsic,
        crop_hw=crop_hw,
        output_hw=output_hw,
        normalize=True,
    )


def omnidrive_student_transform(
    image: Image.Image,
    intrinsic: np.ndarray,
    output_hw: Tuple[int, int] = (224, 224),
    crop_hw: Tuple[int, int] = (320, 640),
) -> Tuple[np.ndarray, np.ndarray]:
    """Use OmniDrive's field of view but retain uint8 input for the student."""
    return _omnidrive_view_transform(
        image,
        intrinsic,
        crop_hw=crop_hw,
        output_hw=output_hw,
        normalize=False,
    )


def parse_planning_trajectory(
    text: str, expected_steps: int = 6, require_exact: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Parse OmniDrive's ``[PT, (x, y), ...]`` planning response.

    Extra prose is accepted.  A zero-padded trajectory and a per-step boolean
    mask are returned so generation failures never silently become targets.
    """
    trajectory = np.zeros((expected_steps, 2), dtype=np.float32)
    mask = np.zeros(expected_steps, dtype=np.bool_)
    if not text:
        return trajectory, mask

    marker = text.find("[PT")
    if marker < 0:
        return trajectory, mask
    segment = text[marker:]
    end = segment.find("]")
    if end >= 0:
        segment = segment[: end + 1]
    points = np.asarray(
        [(float(x), float(y)) for x, y in _POINT_RE.findall(segment)],
        dtype=np.float64,
    ).reshape(-1, 2)
    points = points[
        np.isfinite(points).all(axis=1)
        & (np.abs(points) <= 1_000.0).all(axis=1)
    ]
    if require_exact and len(points) != expected_steps:
        return trajectory, mask
    count = min(expected_steps, len(points))
    if count:
        trajectory[:count] = points[:count].astype(np.float32)
        mask[:count] = True
    return trajectory, mask


def tangent_yaws(trajectory: np.ndarray) -> np.ndarray:
    """Estimate a heading for every trajectory point."""
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if len(trajectory) == 0:
        return np.empty(0, dtype=np.float64)
    deltas = np.diff(np.vstack([np.zeros((1, 2)), trajectory]), axis=0)
    yaws = np.arctan2(deltas[:, 1], deltas[:, 0])
    for index in range(1, len(yaws)):
        if np.linalg.norm(deltas[index]) < 1e-4:
            yaws[index] = yaws[index - 1]
    return yaws


def rectangle_corners(
    center_xy: Sequence[float], yaw: float, length: float, width: float
) -> np.ndarray:
    """Return four counter-clockwise corners of an oriented rectangle."""
    local = np.asarray(
        [[length / 2, width / 2], [-length / 2, width / 2],
         [-length / 2, -width / 2], [length / 2, -width / 2]],
        dtype=np.float64,
    )
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    return local @ rotation.T + np.asarray(center_xy, dtype=np.float64)


def apply_planar_transform(points_xy: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to planar points."""
    points_xy = np.asarray(points_xy, dtype=np.float64)
    homogeneous = np.concatenate(
        [points_xy, np.zeros((len(points_xy), 1)), np.ones((len(points_xy), 1))], axis=1
    )
    return (homogeneous @ np.asarray(transform, dtype=np.float64).T)[:, :2]


def format_planning_trajectory(points: Iterable[Sequence[float]]) -> str:
    formatted = ", ".join(f"({float(x):+.2f}, {float(y):+.2f})" for x, y in points)
    return f"Here is the planning trajectory [PT, {formatted}]."
