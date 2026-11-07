"""Shared inference-efficiency measurements for the paper table."""

from __future__ import annotations

import statistics
import time
from typing import Callable, Iterable

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


def count_unique_parameters(modules: Iterable[nn.Module]) -> int:
    """Count model parameters once, including tied/shared weights only once."""
    seen = set()
    total = 0
    for module in modules:
        for parameter in module.parameters():
            identity = id(parameter)
            if identity not in seen:
                seen.add(identity)
                total += parameter.numel()
    return total


def measure_latency(
    callable_: Callable[[], object], warmup: int, iterations: int, repeats: int
) -> dict:
    for _ in range(warmup):
        callable_()
    torch.cuda.synchronize()

    repeat_rows = []
    for _ in range(repeats):
        values = []
        for _ in range(iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = callable_()
            torch.cuda.synchronize()
            values.append((time.perf_counter() - start) * 1000.0)
        repeat_rows.append(
            {
                "mean_ms": statistics.mean(values),
                "median_ms": statistics.median(values),
                "p95_ms": sorted(values)[int(0.95 * (len(values) - 1))],
            }
        )

    mean_ms = statistics.mean(row["mean_ms"] for row in repeat_rows)
    return {
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms,
        "repeat_count": repeats,
        "iterations_per_repeat": iterations,
        "warmup_iterations": warmup,
        "repeats": repeat_rows,
        "last_output": output,
    }


def measure_cuda_event_latency(
    callable_: Callable[[], object], warmup: int, iterations: int, repeats: int
) -> dict:
    """Match UniDriveVLA's synchronized A40 median-of-repeat timing protocol."""
    if min(warmup, iterations, repeats) < 1:
        raise ValueError("warmup, iterations, and repeats must be positive")
    for _ in range(warmup):
        callable_()
    torch.cuda.synchronize()
    repeat_ms = []
    last_output = None
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            last_output = callable_()
        end.record()
        torch.cuda.synchronize()
        repeat_ms.append(float(start.elapsed_time(end)) / iterations)
    median_ms = statistics.median(repeat_ms)
    gib = 1024 ** 3
    return {
        "milliseconds_per_frame": median_ms,
        "frames_per_second": 1000.0 / median_ms,
        "repeat_milliseconds_per_frame": repeat_ms,
        "warmup_iterations": warmup,
        "iterations_per_repeat": iterations,
        "repeat_count": repeats,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
        "last_output": last_output,
    }


def measure_peak_vram(callable_: Callable[[], object]) -> dict:
    """Measure total peak PyTorch device memory with model weights resident."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    callable_()
    torch.cuda.synchronize()
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
    }


def measure_profiler_flops(callable_: Callable[[], object]) -> dict:
    """Count profiler-supported model FLOPs with one estimator for every path."""
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        with_flops=True,
    ) as profiler:
        callable_()
        torch.cuda.synchronize()
    flop_breakdown = {
        event.key: int(event.flops)
        for event in profiler.key_averages()
        if event.flops
    }
    flops = sum(flop_breakdown.values())
    return {
        "flops": flops,
        "gflops": flops / 1e9,
        "flop_breakdown": flop_breakdown,
        "estimator": "torch.profiler(with_flops=True)",
        "coverage_note": (
            "Counts profiler-supported operators (principally matrix multiplication "
            "and convolution); uses the same estimator for every compared path."
        ),
    }


def measure_efficiency(
    callable_: Callable[[], object],
    modules: Iterable[nn.Module],
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict:
    latency = measure_latency(callable_, warmup, iterations, repeats)
    output = latency.pop("last_output")
    parameters = count_unique_parameters(modules)
    return {
        "parameters": parameters,
        "parameters_m": parameters / 1e6,
        **measure_profiler_flops(callable_),
        **measure_peak_vram(callable_),
        **latency,
        "last_output": output,
    }
