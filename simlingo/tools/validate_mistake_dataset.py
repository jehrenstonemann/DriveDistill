#!/usr/bin/env python3
"""Validate closed-loop rollout integrity before mistake-centered training."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Path ending in data/simlingo/on_policy")
    parser.add_argument("--min-routes", type=int, default=50)
    parser.add_argument("--min-frames", type=int, default=8000)
    parser.add_argument("--min-usable-frames", type=int, default=3000)
    parser.add_argument("--min-speed", type=float, default=0.1)
    parser.add_argument("--skip-first", type=int, default=10)
    parser.add_argument("--prediction-length", type=int, default=11)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args()


def validate_dataset(
    root: Path,
    min_speed: float,
    skip_first: int,
    prediction_length: int,
    history_length: int,
) -> dict[str, Any]:
    result_paths = sorted(root.glob("*/*/Town*/results.json.gz"))
    summary: dict[str, Any] = {
        "result_files": len(result_paths),
        "valid_routes": 0,
        "invalid_routes": 0,
        "frames": 0,
        "trainable_frames": 0,
        "usable_frames": 0,
        "missing_recovery_error": 0,
        "missing_student_prediction": 0,
        "errors": [],
    }

    for result_path in result_paths:
        route_dir = result_path.parent
        try:
            with gzip.open(result_path, "rt", encoding="utf-8") as result_file:
                result = json.load(result_file)
            reported_frames = int(result.get("closed_loop_rollout", {}).get("frames", -1))
            images = sorted((route_dir / "rgb").glob("*.jpg"))
            measurements = sorted((route_dir / "measurements").glob("*.json.gz"))
            if reported_frames < 0 or reported_frames != len(images) or reported_frames != len(measurements):
                raise ValueError(
                    f"frame mismatch: reported={reported_frames}, images={len(images)}, "
                    f"measurements={len(measurements)}"
                )

            trainable_stop = reported_frames - prediction_length - history_length - 1
            trainable_indices = range(skip_first, max(skip_first, trainable_stop))
            usable = 0
            for index in trainable_indices:
                measurement_path = route_dir / "measurements" / f"{index:04}.json.gz"
                with gzip.open(measurement_path, "rt", encoding="utf-8") as measurement_file:
                    measurement = json.load(measurement_file)
                if "closed_loop_recovery_error" not in measurement:
                    summary["missing_recovery_error"] += 1
                if not measurement.get("student_speed_waypoints"):
                    summary["missing_student_prediction"] += 1
                    continue
                if float(measurement.get("speed", 0.0)) >= min_speed:
                    usable += 1

            summary["valid_routes"] += 1
            summary["frames"] += reported_frames
            summary["trainable_frames"] += len(trainable_indices)
            summary["usable_frames"] += usable
        except (OSError, ValueError, json.JSONDecodeError) as error:
            summary["invalid_routes"] += 1
            summary["errors"].append(f"{result_path}: {error}")

    return summary


def main() -> None:
    args = parse_args()
    summary = validate_dataset(
        args.root,
        min_speed=args.min_speed,
        skip_first=args.skip_first,
        prediction_length=args.prediction_length,
        history_length=args.history_length,
    )
    failures = []
    if summary["valid_routes"] < args.min_routes:
        failures.append(f"valid routes {summary['valid_routes']} < {args.min_routes}")
    if summary["frames"] < args.min_frames:
        failures.append(f"frames {summary['frames']} < {args.min_frames}")
    if summary["usable_frames"] < args.min_usable_frames:
        failures.append(
            f"usable moving frames {summary['usable_frames']} < {args.min_usable_frames}"
        )
    if summary["missing_recovery_error"]:
        failures.append(
            f"{summary['missing_recovery_error']} trainable frames lack recovery error"
        )
    if summary["missing_student_prediction"]:
        failures.append(
            f"{summary['missing_student_prediction']} trainable frames lack student predictions"
        )

    if args.as_json:
        print(json.dumps({**summary, "failures": failures}, indent=2))
    else:
        print(
            "Mistake dataset: "
            f"{summary['valid_routes']} valid routes, {summary['frames']} frames, "
            f"{summary['trainable_frames']} trainable frames, "
            f"{summary['usable_frames']} usable moving frames"
        )
        for error in summary["errors"][:20]:
            print(f"Invalid: {error}")
        for failure in failures:
            print(f"FAILED: {failure}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
