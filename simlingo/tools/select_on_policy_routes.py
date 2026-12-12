#!/usr/bin/env python3
"""Select a deterministic subset of CARLA routes for on-policy collection."""

from __future__ import annotations

import argparse
from collections import defaultdict
import random
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-ids", nargs="*", type=int, default=[])
    parser.add_argument("--route-ids", nargs="*", type=int, default=[])
    parser.add_argument("--scenario-types", nargs="*", default=[])
    parser.add_argument(
        "--per-scenario",
        type=int,
        default=0,
        help="Routes per requested scenario type; 0 selects every matching route.",
    )
    parser.add_argument(
        "--allow-fewer",
        action="store_true",
        help="Use all available routes when a scenario has fewer than --per-scenario.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count < 1 and not args.scenario_types and not args.route_ids:
        raise ValueError("--count must be positive.")
    if args.per_scenario < 0:
        raise ValueError("--per-scenario cannot be negative.")

    tree = ET.parse(args.input)
    excluded_ids = set(args.exclude_ids)
    routes = [
        route
        for route in tree.getroot().iter("route")
        if int(route.get("id", "0")) not in excluded_ids
    ]
    rng = random.Random(args.seed)
    if args.route_ids:
        requested_ids = set(args.route_ids)
        selected = [route for route in routes if int(route.get("id", "0")) in requested_ids]
        found_ids = {int(route.get("id", "0")) for route in selected}
        missing_ids = requested_ids - found_ids
        if missing_ids:
            raise ValueError(f"Requested route IDs were not found: {sorted(missing_ids)}")
    elif args.scenario_types:
        routes_by_scenario = defaultdict(list)
        for route in routes:
            scenario_types = {scenario.get("type") for scenario in route.iter("scenario")}
            for scenario_type in scenario_types:
                routes_by_scenario[scenario_type].append(route)

        selected_by_id = {}
        for scenario_type in args.scenario_types:
            candidates = routes_by_scenario.get(scenario_type, [])
            requested = args.per_scenario or len(candidates)
            if len(candidates) < requested and not args.allow_fewer:
                raise ValueError(
                    f"Requested {requested} routes for {scenario_type}, but only "
                    f"{len(candidates)} remain after exclusions."
                )
            for route in rng.sample(candidates, min(requested, len(candidates))):
                selected_by_id[int(route.get("id", "0"))] = route
        selected = list(selected_by_id.values())
        if not selected:
            raise ValueError("No routes matched --scenario-types.")
    else:
        if args.count > len(routes):
            raise ValueError(
                f"Requested {args.count} routes, but {len(routes)} remain after exclusions."
            )
        selected = rng.sample(routes, args.count)
    selected.sort(key=lambda route: int(route.get("id", "0")))

    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to replace an existing route directory: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True)

    for route in selected:
        route_id = int(route.get("id", "0"))
        output_tree = ET.ElementTree(ET.Element("routes"))
        output_tree.getroot().append(route)
        output_tree.write(
            args.output_dir / f"route_{route_id:03d}.xml",
            encoding="utf-8",
            xml_declaration=True,
        )

    route_ids = ", ".join(route.get("id", "unknown") for route in selected)
    print(f"Selected {len(selected)} routes from {args.input}: {route_ids}")


if __name__ == "__main__":
    main()
