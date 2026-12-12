"""Benchmark one-decision nuScenes latency for OmniDrive and the student."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

MEASURE_FLOPS = False


def timed(callable_):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = callable_()
    torch.cuda.synchronize()
    return value, (time.perf_counter() - start) * 1000.0


def summary(values):
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def parameter_summary(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total": total,
        "total_millions": total / 1e6,
        "trainable": trainable,
        "trainable_millions": trainable / 1e6,
    }


def student_parameter_summary(model):
    language_ids = {id(parameter) for parameter in model.explanation_head.parameters()}
    core = sum(
        parameter.numel()
        for parameter in model.parameters()
        if id(parameter) not in language_ids
    )
    language = sum(parameter.numel() for parameter in model.explanation_head.parameters())
    total = sum(parameter.numel() for parameter in model.parameters())
    if core + language != total:
        raise RuntimeError(
            f"student parameter split mismatch: core={core}, language={language}, total={total}"
        )
    return {
        "without_language": core,
        "without_language_millions": core / 1e6,
        "language_branch": language,
        "language_branch_millions": language / 1e6,
        "with_language": total,
        "with_language_millions": total / 1e6,
    }


def fps_summary(values):
    result = summary(values)
    result["fps"] = 1000.0 / result["mean_ms"]
    return result


def peak_vram_mb(callable_):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    callable_()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


def profiler_flops(callable_):
    if not MEASURE_FLOPS:
        return {"measured": False}
    # PyTorch reports FLOPs for the operators it knows how to count (primarily
    # matrix multiplications and convolutions). Keep this explicitly labelled as
    # an estimate because custom CUDA operators are not included.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        with_flops=True,
    ) as profile:
        callable_()
        torch.cuda.synchronize()
    flops = sum(event.flops for event in profile.key_averages() if event.flops)
    return {
        "profiler_estimated": flops,
        "profiler_estimated_gflops": flops / 1e9,
        "note": "Supported matmul/conv operators only; custom operators may be omitted.",
    }


def records_for_token(manifest, token):
    records = [json.loads(line) for line in Path(manifest).open() if line.strip()]
    lookup = {record["token"]: record for record in records}
    current = lookup[token]
    previous = lookup[current["prev"]]
    previous2 = lookup[previous["prev"]]
    return lookup, [previous2, previous, current]


def student(args):
    import hydra
    from omegaconf import OmegaConf
    from simlingo_base_training.nuscenes.dataset import (
        NuScenesManifestDataset,
        omnidrive_state_vector,
    )
    from simlingo_base_training.nuscenes.language import DrivingExplanationTokenizer

    cfg = OmegaConf.load(args.config)
    cfg.model.stage1_ckpt = args.checkpoint
    cfg.model.teacher_seed_path = ""
    cfg.model.allow_random_seeds = True
    model = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    net = model.student.to(args.device).eval()
    tokenizer = DrivingExplanationTokenizer(cfg.data_module.language_tokenizer_path)
    dataset = NuScenesManifestDataset.__new__(NuScenesManifestDataset)
    dataset.data_root = Path(args.data_root)
    dataset.student_image_size = (224, 224)
    lookup, records = records_for_token(args.manifest, args.token)
    dataset.records_by_token = lookup

    def make_current(record):
        images, intrinsics, extrinsics, _ = dataset._load_frame(record)
        return {
            "images": torch.from_numpy(images)[None].to(args.device),
            "intrinsics": torch.from_numpy(intrinsics)[None].float().to(args.device),
            "extrinsics": torch.from_numpy(extrinsics)[None].float().to(args.device),
            "ego_pose": torch.as_tensor([record["ego_pose"]], dtype=torch.float32, device=args.device),
            "state": torch.from_numpy(omnidrive_state_vector(record, lookup))[None].to(args.device),
            "scene_token": record["scene_token"],
        }

    inputs = [make_current(record) for record in records]
    with torch.inference_mode():
        _, cache = net.forward_stream(inputs[0])
        _, base_cache = net.forward_stream(inputs[1], cache)

        def core():
            return net.forward_stream(inputs[2], base_cache)[0]

        for _ in range(args.warmup):
            core()
        core_times = [timed(core)[1] for _ in range(args.repeats)]
        core_peak_vram = peak_vram_mb(core)
        core_flops = profiler_flops(core)
        output = core()
        scene = net.explanation_head.scene_tokens(
            output["object_carrier"], output["map_carrier"],
            output["state_token"], output["trajectory"],
        )

        def language():
            return net.explanation_head.generate(
                scene, tokenizer.bos_id, tokenizer.eos_id, args.max_new_tokens
            )

        for _ in range(args.warmup):
            language()
        language_values = [timed(language) for _ in range(args.repeats)]
        language_times = [item[1] for item in language_values]
        token_counts = [int(item[0].shape[1]) for item in language_values]
        language_flops = profiler_flops(language)
        def full():
            value = core()
            value_scene = net.explanation_head.scene_tokens(
                value["object_carrier"], value["map_carrier"],
                value["state_token"], value["trajectory"],
            )
            tokens = net.explanation_head.generate(
                value_scene, tokenizer.bos_id, tokenizer.eos_id, args.max_new_tokens
            )
            return value, tokens

        for _ in range(args.warmup):
            full()
        full_values = [timed(full) for _ in range(args.repeats)]
        total_times = [item[1] for item in full_values]
        full_peak_vram = peak_vram_mb(full)
        full_flops = profiler_flops(full)
    return {
        "model": "student",
        "parameter_dtypes": sorted({str(p.dtype) for p in net.parameters()}),
        "input": "one current six-camera frame with two-frame feature cache",
        "parameters": student_parameter_summary(net),
        "trajectory_only": {
            **fps_summary(core_times),
            "peak_vram_mb": core_peak_vram,
            "flops": core_flops,
        },
        "language_decode": {
            **summary(language_times),
            "tokens_mean": statistics.mean(token_counts),
            "ms_per_token": statistics.mean(
                elapsed / count for elapsed, count in zip(language_times, token_counts)
            ),
            "flops": language_flops,
        },
        "trajectory_plus_language": {
            **fps_summary(total_times),
            "peak_vram_mb": full_peak_vram,
            "flops": full_flops,
        },
        "generated_text": tokenizer.decode(full_values[-1][0][1][0].tolist()),
    }


def teacher(args):
    from simlingo_base_training.cache_omnidrive_teacher import _teacher_batch
    from simlingo_base_training.nuscenes.teacher import OmniDriveTeacher

    _, records = records_for_token(args.manifest, args.token)
    batch = _teacher_batch(records[-1], Path(args.data_root))
    model = OmniDriveTeacher(
        args.omnidrive_repo, args.teacher_config, args.checkpoint,
        device=args.device, max_new_tokens=args.max_new_tokens, do_sample=False,
    )
    # Benchmark driving explanations, not numeric trajectory text generation.
    model._planning_input_ids = lambda location: model._prompt_input_ids(
        location, "What should be your next action and why?")

    def core():
        model.reset_memory()
        model.current_scene_token = None
        return model(batch, generate_planning=False)

    for _ in range(args.warmup):
        core()
    core_times = [timed(core)[1] for _ in range(args.repeats)]
    core_peak_vram = peak_vram_mb(core)
    core_flops = profiler_flops(core)
    generate_times, token_counts = [], []
    original_generate = model.model.lm_head.generate
    last_ids = None

    def measured_generate(*call_args, **kwargs):
        nonlocal last_ids
        last_ids, elapsed = timed(lambda: original_generate(*call_args, **kwargs))
        generate_times.append(elapsed)
        token_counts.append(int(last_ids.shape[1]))
        return last_ids

    model.model.lm_head.generate = measured_generate

    def full():
        model.reset_memory()
        model.current_scene_token = None
        return model(batch, generate_planning=True)

    for _ in range(args.warmup):
        full()
    generate_times.clear()
    token_counts.clear()
    full_values = [timed(full) for _ in range(args.repeats)]
    full_times = [item[1] for item in full_values]
    full_peak_vram = peak_vram_mb(full)
    full_flops = profiler_flops(full)
    return {
        "model": "teacher",
        "parameter_dtypes": sorted({str(p.dtype) for p in model.model.parameters()}),
        "input": "one current six-camera frame with temporal memory reset",
        "parameters": parameter_summary(model.model),
        "perception_only": {
            **fps_summary(core_times),
            "peak_vram_mb": core_peak_vram,
            "flops": core_flops,
        },
        "language_decode": {
            **summary(generate_times),
            "tokens_mean": statistics.mean(token_counts),
            "ms_per_token": statistics.mean(
                elapsed / count for elapsed, count in zip(generate_times, token_counts)
            ),
        },
        "perception_plus_language": {
            **fps_summary(full_times),
            "peak_vram_mb": full_peak_vram,
            "flops": full_flops,
        },
        "generated_text": full_values[-1][0]["planning_text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("student", "teacher"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config")
    parser.add_argument("--teacher-config", default="projects/configs/OmniDrive/mask_eva_lane_det_vlm.py")
    parser.add_argument("--omnidrive-repo", default=None)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--output", required=True)
    parser.add_argument("--measure-flops", action="store_true")
    args = parser.parse_args()
    if args.mode == "teacher" and not args.omnidrive_repo:
        parser.error("--omnidrive-repo is required in teacher mode")
    global MEASURE_FLOPS
    MEASURE_FLOPS = args.measure_flops
    result = student(args) if args.mode == "student" else teacher(args)
    result["benchmark"] = dict(gpu=torch.cuda.get_device_name(args.device),
                               torch_version=torch.__version__, checkpoint=args.checkpoint,
                               token=args.token, warmup=args.warmup, repeats=args.repeats,
                               max_new_tokens=args.max_new_tokens, do_sample=False,
                               batch_size=1, timed_scope="GPU-resident inputs; excludes image loading")
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
