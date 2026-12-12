#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--baseline-res", type=Path, required=True)
    parser.add_argument("--candidate-res", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def expected_route_ids(routes_dir):
    route_ids = []
    for route_path in sorted(routes_dir.glob("*.xml")):
        route_ids.append(route_path.stem.rsplit("_", maxsplit=1)[-1].zfill(3))
    if len(route_ids) != 220 or len(set(route_ids)) != 220:
        raise ValueError(
            f"Expected 220 distinct routes in {routes_dir}, found {len(route_ids)} files "
            f"and {len(set(route_ids))} distinct IDs."
        )
    return route_ids


def load_scores(result_dir, route_ids):
    rows = {}
    errors = []
    for route_id in route_ids:
        result_path = result_dir / f"{route_id}_res.json"
        if not result_path.is_file():
            errors.append(f"missing {result_path}")
            continue

        try:
            with result_path.open("r", encoding="utf-8") as result_file:
                data = json.load(result_file)
            checkpoint = data["_checkpoint"]
            progress = checkpoint["progress"]
            records = checkpoint["records"]
            if len(progress) < 2 or progress[0] < progress[1]:
                raise ValueError(f"incomplete progress {progress}")
            if len(records) != 1:
                raise ValueError(f"expected one record, found {len(records)}")
            record = records[0]
            scores = record["scores"]
            rows[route_id] = {
                "driving_score": float(scores["score_composed"]),
                "route_completion": float(scores["score_route"]),
                "infraction_penalty": float(scores["score_penalty"]),
                "status": record.get("status", ""),
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"invalid {result_path}: {error}")

    if errors:
        preview = "\n".join(errors[:20])
        raise ValueError(f"Found {len(errors)} invalid route results:\n{preview}")
    return rows


def metric_mean(rows, metric):
    return float(np.mean([row[metric] for row in rows.values()]))


def main():
    args = parse_args()
    route_ids = expected_route_ids(args.routes)
    baseline = load_scores(args.baseline_res, route_ids)
    candidate = load_scores(args.candidate_res, route_ids)

    deltas = np.asarray(
        [candidate[route_id]["driving_score"] - baseline[route_id]["driving_score"] for route_id in route_ids],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42)
    bootstrap_indices = rng.integers(0, len(deltas), size=(10000, len(deltas)))
    bootstrap_means = deltas[bootstrap_indices].mean(axis=1)
    confidence_interval = np.percentile(bootstrap_means, [2.5, 97.5])

    summary = {
        "route_count": len(route_ids),
        "baseline": {
            "driving_score": metric_mean(baseline, "driving_score"),
            "route_completion": metric_mean(baseline, "route_completion"),
            "infraction_penalty": metric_mean(baseline, "infraction_penalty"),
        },
        "candidate": {
            "driving_score": metric_mean(candidate, "driving_score"),
            "route_completion": metric_mean(candidate, "route_completion"),
            "infraction_penalty": metric_mean(candidate, "infraction_penalty"),
        },
        "paired_driving_score": {
            "mean_delta": float(deltas.mean()),
            "bootstrap_95_ci": [float(value) for value in confidence_interval],
            "candidate_wins": int((deltas > 0).sum()),
            "ties": int((deltas == 0).sum()),
            "baseline_wins": int((deltas < 0).sum()),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
        output_file.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
