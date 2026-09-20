#!/usr/bin/env python3
"""Select a step-matched checkpoint from complete held-out Bench2Drive screens."""

import argparse
import json
from pathlib import Path
from statistics import mean


VALID_STATUSES = {
    "Completed",
    "Failed - Agent deviated from the route",
    "Failed - Agent got blocked",
    "Failed - Agent timed out",
}


def route_ids(route_root: Path):
    ids = [path.stem.rsplit("_", 1)[-1].zfill(3) for path in sorted(route_root.glob("*.xml"))]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError(f"Expected three distinct screen routes in {route_root}, found {ids}.")
    return ids


def screen_score(result_root: Path, step: int, seeds, ids):
    scores = []
    for seed in seeds:
        for route_id in ids:
            path = (
                result_root / f"step_{step:04d}" / "simlingo_student" /
                "bench2drive" / str(seed) / "res" / f"{route_id}_res.json"
            )
            with path.open("r", encoding="utf-8") as result_file:
                checkpoint = json.load(result_file)["_checkpoint"]
            progress = checkpoint["progress"]
            records = checkpoint["records"]
            if len(progress) < 2 or progress[0] < progress[1] or len(records) != 1:
                raise ValueError(f"Incomplete screen result: {path}")
            record = records[0]
            if record.get("status") not in VALID_STATUSES:
                raise ValueError(f"Invalid simulator/agent status at {path}: {record.get('status')}")
            scores.append(float(record["scores"]["score_composed"]))
    return mean(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    ids = route_ids(args.routes)
    candidates = []
    for step in args.steps:
        checkpoint = args.checkpoint_root / f"epoch=000-step={step:06d}.ckpt"
        if not checkpoint.is_dir() or not (checkpoint / "latest").is_file():
            raise FileNotFoundError(f"Missing DeepSpeed checkpoint: {checkpoint}")
        candidates.append({
            "step": step,
            "checkpoint": str(checkpoint),
            "screen_mean_driving_score": screen_score(args.result_root, step, args.seeds, ids),
        })

    selected = max(candidates, key=lambda row: (row["screen_mean_driving_score"], -row["step"]))
    summary = {
        "selection_rule": "Highest mean driving score on three held-out routes x five seeds; earliest step breaks ties",
        "route_ids": ids,
        "seeds": args.seeds,
        "candidates": candidates,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
        output_file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
