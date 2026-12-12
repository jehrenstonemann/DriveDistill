"""Evaluate student predictions or cached OmniDrive plans on nuScenes."""

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from simlingo_base_training.nuscenes import TEACHER_CACHE_SCHEMA_VERSION
from simlingo_base_training.nuscenes.metrics import (
    NuScenesPlanningEvaluator,
    load_predictions,
)


def _load_teacher_predictions(cache_dir: str, manifest_path: str) -> Dict[str, np.ndarray]:
    root = Path(cache_dir).expanduser().resolve()
    records = [
        json.loads(line)
        for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    predictions: Dict[str, np.ndarray] = {}
    for record in records:
        if not all(record["future_mask"]):
            continue
        token = record["token"]
        path = root / token[:2] / f"{token}.pt"
        if not path.is_file():
            continue
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            value = torch.load(path, map_location="cpu")
        if value.get("schema_version") != TEACHER_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"{path} uses cache schema {value.get('schema_version')}; "
                f"expected {TEACHER_CACHE_SCHEMA_VERSION}"
            )
        trajectory = value.get("teacher_trajectory")
        mask = value.get("teacher_trajectory_mask")
        if (
            torch.is_tensor(trajectory)
            and tuple(trajectory.shape) == (6, 2)
            and torch.is_tensor(mask)
            and tuple(mask.shape) == (6,)
            and bool(mask.all())
        ):
            predictions[token] = trajectory.float().numpy()
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions")
    source.add_argument(
        "--teacher-cache-dir",
        help="Evaluate full six-point plans stored by cache_omnidrive_teacher.py",
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True, help="Usually <manifest-dir>/val.jsonl")
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--output", help="Write the metrics JSON to this path")
    parser.add_argument("--skip-collision", action="store_true")
    parser.add_argument("--skip-boundary", action="store_true")
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail unless every full-horizon manifest sample has a valid prediction",
    )
    args = parser.parse_args()

    predictions = (
        load_predictions(args.predictions)
        if args.predictions
        else _load_teacher_predictions(args.teacher_cache_dir, args.manifest)
    )
    evaluator = NuScenesPlanningEvaluator(
        args.data_root,
        args.version,
        args.manifest,
        collision=not args.skip_collision,
        boundary=not args.skip_boundary,
        require_complete=args.require_complete,
    )
    result = evaluator.evaluate(predictions)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
