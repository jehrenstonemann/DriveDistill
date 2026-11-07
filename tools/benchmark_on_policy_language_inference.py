"""Measure post-on-policy RT-VLA vision and vision+language latency.

Run this with the stack_ncsa source tree first on PYTHONPATH.  The Stage-2
checkpoint supplies the language LLM, Perceiver, and projection weights.  The
selected step-2,400 checkpoint supplies the driving student, replacing the
older Stage-1 student embedded in the language checkpoint.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn

from simlingo_base_training.models.language_runtime import (
    LanguageRuntime,
    driving_and_language_forward,
)
from simlingo_base_training.utils.custom_types import DrivingInput
from team_code.agent_simlingo_student import _build_student_driving_model, _load_student_state_dict
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics
from tools.inference_efficiency import measure_cuda_event_latency, measure_efficiency


def build_input(rgb_path: Path, measurement_path: Path, device: torch.device) -> DrivingInput:
    camera = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if camera is None:
        raise ValueError(f"Cannot decode RGB frame: {rgb_path}")
    camera = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
    camera = camera[: int(camera.shape[0] - (camera.shape[0] * 4.8) // 16), :, :]
    height, width = camera.shape[:2]
    chw = np.transpose(camera, (2, 0, 1)).astype(np.float32)
    images = torch.from_numpy(chw).contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
    with gzip.open(measurement_path, "rt", encoding="utf-8") as handle:
        measurement = json.load(handle)
    route = [measurement["target_point"], measurement["target_point_next"]]
    dtype = torch.bfloat16
    return DrivingInput(
        camera_images=images,
        image_sizes=None,
        camera_intrinsics=get_camera_intrinsics(width, height, 110).to(device).unsqueeze(0).unsqueeze(0),
        camera_extrinsics=get_camera_extrinsics().to(device).unsqueeze(0).unsqueeze(0),
        vehicle_speed=torch.tensor([[measurement["speed"]]], device=device, dtype=dtype),
        map_route=torch.tensor([route], device=device, dtype=dtype),
        target_point=torch.tensor([measurement["target_point"]], device=device, dtype=dtype),
    )


@torch.inference_mode()
def vision_forward(student: nn.Module, driving_input: DrivingInput):
    return student(driving_input)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driving-checkpoint", type=Path, required=True)
    parser.add_argument("--language-checkpoint", type=Path, required=True)
    parser.add_argument("--driving-config", type=Path, required=True)
    parser.add_argument("--sample-rgb", type=Path, required=True)
    parser.add_argument("--sample-measurement", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--attention-implementation", choices=("eager", "sdpa"), default="sdpa")
    parser.add_argument("--vision-warmup", type=int, default=50)
    parser.add_argument("--vision-iterations", type=int, default=200)
    parser.add_argument("--language-warmup", type=int, default=10)
    parser.add_argument("--language-iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--timing-protocol",
        choices=("efficiency", "unidrive_cuda_events"),
        default="efficiency",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    for path in (
        args.driving_checkpoint,
        args.language_checkpoint,
        args.driving_config,
        args.sample_rgb,
        args.sample_measurement,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    device = torch.device("cuda")
    cfg = OmegaConf.load(args.driving_config)
    student = _build_student_driving_model(cfg, device)
    student_state = _load_student_state_dict(str(args.driving_checkpoint))
    missing, unexpected = student.load_state_dict(student_state, strict=False)
    del student_state
    # stack_ncsa added token embedding/output weights to the tiny driving LLM
    # after this driving checkpoint was trained. They are only used by the old
    # in-model language path; the driving forward and separate Stage-2 language
    # branch do not reference them.
    allowed_driving_missing = {
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    }
    bad_missing = [key for key in missing if key not in allowed_driving_missing]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Driving checkpoint mismatch: missing={bad_missing}, unexpected={unexpected[:10]}"
        )
    student.eval()
    if args.attention_implementation == "sdpa":
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    driving_input = build_input(args.sample_rgb, args.sample_measurement, device)

    torch.backends.cudnn.benchmark = True
    if args.timing_protocol == "unidrive_cuda_events":
        vision = measure_cuda_event_latency(
            lambda: vision_forward(student, driving_input),
            warmup=args.vision_warmup,
            iterations=args.vision_iterations,
            repeats=args.repeats,
        )
    else:
        vision = measure_efficiency(
            lambda: vision_forward(student, driving_input),
            modules=(student,),
            warmup=args.vision_warmup,
            iterations=args.vision_iterations,
            repeats=args.repeats,
        )
    # Load the language branch only after the standalone driving measurement so
    # its resident weights are not attributed to the vision-only peak VRAM.
    language = LanguageRuntime.from_checkpoint(
        args.language_checkpoint, device, args.attention_implementation
    )

    @torch.inference_mode()
    def combined_call():
        return driving_and_language_forward(
            student,
            language,
            driving_input,
            args.max_new_tokens,
            force_max_tokens=True,
        )

    if args.timing_protocol == "unidrive_cuda_events":
        combined = measure_cuda_event_latency(
            combined_call,
            warmup=args.language_warmup,
            iterations=args.language_iterations,
            repeats=args.repeats,
        )
    else:
        combined = measure_efficiency(
            combined_call,
            modules=(student, language),
            warmup=args.language_warmup,
            iterations=args.language_iterations,
            repeats=args.repeats,
        )
    combined_output = combined.pop("last_output")
    vision_output = vision.pop("last_output")
    sampled = combined_output[2]
    driving_diffs = {}
    for name, direct, with_language in zip(
        ("speed_wps", "route"), vision_output, combined_output[:2]
    ):
        if direct is None or with_language is None:
            driving_diffs[name] = None
        else:
            driving_diffs[name] = float(
                (direct.float() - with_language.float()).abs().max().item()
            )
    text = language.lang_llm.tokenizer.batch_decode(sampled, skip_special_tokens=True)[0]

    report = {
        "benchmark": "post_on_policy_step2400_inference",
        "source_revision": "wangdefa/stack_ncsa@7f862a07e2e7501563770defdc1feb679cb1b31e",
        "driving_checkpoint": str(args.driving_checkpoint),
        "language_checkpoint": str(args.language_checkpoint),
        "composition": "Stage-2 language/Perceiver/projection weights with driving student replaced by selected on-policy step 2400",
        "driving_checkpoint_missing_keys": list(missing),
        "driving_checkpoint_unexpected_keys": list(unexpected),
        "driving_policy_semantics": "Validated uncompressed step-2400 driving path is preserved; Perceiver-compressed features are used only for the Stage-2 language path",
        "timed_scope": "GPU-resident model inference only; excludes JPEG decode, CPU preprocessing, host-to-device transfer, PID control, and CARLA",
        "timing_protocol": args.timing_protocol,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "input_shape": list(driving_input.camera_images.shape),
        "max_new_tokens": args.max_new_tokens,
        "generation_protocol": "exactly max_new_tokens (EOS stopping disabled)",
        "language_attention_implementation": args.attention_implementation,
        "generated_tokens": int(sampled.shape[1]),
        "generated_text": text,
        "driving_output_max_abs_diff": driving_diffs,
        "vision_only": vision,
        "vision_language": combined,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
