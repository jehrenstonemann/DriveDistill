"""Benchmark the student-only forward path used by SimlingoStudentAgent.

The input is a recorded CARLA RGB frame and its route/speed measurement. JPEG
decoding, image cropping, device transfers, checkpoint loading, and CARLA control
are outside the timed region. Each timed call synchronizes CUDA to measure
single-frame latency rather than batched throughput.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from simlingo_base_training.utils.custom_types import DrivingInput
from team_code.agent_simlingo_student import (
    _build_student_driving_model,
    _load_student_state_dict,
)
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics


def make_input(rgb_path: Path, measurement_path: Path, device: torch.device) -> DrivingInput:
    camera = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if camera is None:
        raise ValueError(f"Cannot decode RGB frame: {rgb_path}")
    # Match SimlingoStudentAgent.tick: BGR -> RGB, cut the lower 30%, CHW float32.
    camera = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
    camera = camera[: int(camera.shape[0] - (camera.shape[0] * 4.8) // 16), :, :]
    height, width = camera.shape[:2]
    camera_chw = np.transpose(camera, (2, 0, 1)).astype(np.float32)
    images = torch.from_numpy(camera_chw).contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)

    with gzip.open(measurement_path, "rt", encoding="utf-8") as handle:
        measurement = json.load(handle)
    route = [measurement["target_point"], measurement["target_point_next"]]
    intrinsics = get_camera_intrinsics(width, height, 110).to(device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    extrinsics = get_camera_extrinsics().to(device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return DrivingInput(
        camera_images=images,
        image_sizes=None,
        camera_intrinsics=intrinsics,
        camera_extrinsics=extrinsics,
        vehicle_speed=torch.tensor([[measurement["speed"]]], device=device, dtype=torch.bfloat16),
        map_route=torch.tensor([route], device=device, dtype=torch.bfloat16),
        target_point=torch.tensor([measurement["target_point"]], device=device, dtype=torch.bfloat16),
    )


def benchmark_one(checkpoint: Path, config: Path, driving_input: DrivingInput, warmup: int, iterations: int, repeats: int) -> dict:
    cfg = OmegaConf.load(config)
    if OmegaConf.select(cfg, "data_module.use_global_img") is not None:
        cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
    device = torch.device("cuda")
    model = _build_student_driving_model(cfg, device)
    state = _load_student_state_dict(str(checkpoint))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
    model.eval()
    torch.backends.cudnn.benchmark = True

    with torch.no_grad():
        for _ in range(warmup):
            model(driving_input)
        torch.cuda.synchronize()

        repeats_data = []
        for _ in range(repeats):
            wall_ms = []
            gpu_ms = []
            for _ in range(iterations):
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                wall_start = time.perf_counter()
                start_event.record()
                model(driving_input)
                end_event.record()
                torch.cuda.synchronize()
                wall_ms.append((time.perf_counter() - wall_start) * 1000)
                gpu_ms.append(start_event.elapsed_time(end_event))
            repeats_data.append({
                "wall_mean_ms": statistics.mean(wall_ms),
                "wall_median_ms": statistics.median(wall_ms),
                "wall_p95_ms": sorted(wall_ms)[int(0.95 * (iterations - 1))],
                "gpu_mean_ms": statistics.mean(gpu_ms),
            })

    del model, state
    torch.cuda.empty_cache()
    return {
        "checkpoint": str(checkpoint),
        "warmup_frames": warmup,
        "timed_frames_per_repeat": iterations,
        "repeat_count": repeats,
        "repeats": repeats_data,
        "wall_mean_ms": statistics.mean(item["wall_mean_ms"] for item in repeats_data),
        "gpu_mean_ms": statistics.mean(item["gpu_mean_ms"] for item in repeats_data),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample-rgb", type=Path, required=True)
    parser.add_argument("--sample-measurement", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Inference timing requires a CUDA GPU")
    if min(args.warmup, args.iterations, args.repeats) < 1:
        raise ValueError("Warmup, iterations, and repeats must all be positive")
    for path in [*args.checkpoint, args.config, args.sample_rgb, args.sample_measurement]:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {args.output}")

    driving_input = make_input(args.sample_rgb, args.sample_measurement, torch.device("cuda"))
    report = {
        "benchmark": "student_model_forward_cuda_synchronized",
        "timed_scope": "DrivingModel.forward on preprocessed, GPU-resident real CARLA observation; no JPEG decoding, transfer, control, or CARLA simulation",
        "gpu": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "config": str(args.config),
        "sample_rgb": str(args.sample_rgb),
        "sample_measurement": str(args.sample_measurement),
        "input_shape": list(driving_input.camera_images.shape),
        "runs": [],
    }
    for checkpoint in args.checkpoint:
        print(f"Benchmarking {checkpoint}", flush=True)
        run = benchmark_one(checkpoint, args.config, driving_input, args.warmup, args.iterations, args.repeats)
        report["runs"].append(run)
        print(f"Wall {run['wall_mean_ms']:.3f} ms/frame; GPU {run['gpu_mean_ms']:.3f} ms/frame", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
