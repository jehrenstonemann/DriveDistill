import json
import os
import platform
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from transformers import AutoProcessor, AutoTokenizer
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from simlingo_training.config import TrainConfig
from tools.inference_efficiency import measure_cuda_event_latency, measure_efficiency

REPO_ROOT = Path(__file__).resolve().parent
# If unset, profiling uses the first deterministic (seed-42) dataloader batch.
TARGET_MEASUREMENT = os.environ.get("SIMLINGO_PROFILE_MEASUREMENT") or None

# decode run id for user customize search
def decode_run_id(run_id_tensor):
    vals = run_id_tensor[0].cpu().numpy().tolist()
    return bytes([x for x in vals if x != 0]).decode("utf-8")

# search
def get_user_selected_batch(train_loader, target_measurement):
    print(">>> entered get_user_selected_batch", flush=True)

    if target_measurement is None:
        print(">>> target is None", flush=True)
        return next(iter(train_loader))

    target_measurement = os.path.normpath(target_measurement)
    print(f"Searching dataloader for target measurement:\n{target_measurement}", flush=True)

    for batch_idx, batch in enumerate(train_loader):
        batch_run_id = decode_run_id(batch.run_id)
        if batch_idx % 100 == 0:
            print(f"[search] batch_idx={batch_idx} run_id={batch_run_id}", flush=True)
        if os.path.normpath(batch_run_id) == target_measurement:
            print(f"Found target batch at dataloader step {batch_idx}", flush=True)
            return batch

    raise ValueError(f"Target measurement not found in train_dataloader:\n{target_measurement}")

def move_to_cuda(x):
    if torch.is_tensor(x):
        return x.cuda(non_blocking=True)
    elif isinstance(x, dict):
        return {k: move_to_cuda(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [move_to_cuda(v) for v in x]
    elif isinstance(x, tuple) and hasattr(x, "_fields"):  # namedtuple
        return type(x)(*(move_to_cuda(v) for v in x))
    elif isinstance(x, tuple):
        return tuple(move_to_cuda(v) for v in x)
    elif hasattr(x, "__dict__"):
        for k, v in x.__dict__.items():
            setattr(x, k, move_to_cuda(v))
        return x
    else:
        return x

@hydra.main(config_path="simlingo_training/config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(42)

    load_path = os.environ.get(
        "SIMLINGO_TEACHER_CKPT",
        str(REPO_ROOT / "simlingo_weights/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"),
    )
    output_path = Path(
        os.environ.get(
            "SIMLINGO_TEACHER_BENCHMARK_OUTPUT",
            str(REPO_ROOT / "eval_results/Bench2Drive/simlingo_teacher_efficiency.json"),
        )
    )
    max_new_tokens = int(os.environ.get("SIMLINGO_PROFILE_MAX_NEW_TOKENS", "20"))

    print("Loading processor...")
    if "2B" in cfg.model.language_model.variant:
        processor = AutoTokenizer.from_pretrained(
            cfg.model.language_model.variant, trust_remote_code=True, use_fast=False
        )
    else:
        processor = AutoProcessor.from_pretrained(
            cfg.model.language_model.variant, trust_remote_code=True, use_fast=False
        )

    model_type_name = cfg.model.vision_model.variant.split("/")[1]
    cache_dir = f"pretrained/{model_type_name}"

    print("Building training datamodule...")
    data_module = hydra.utils.instantiate(
        cfg.data_module,
        processor=processor,
        encoder_variant=cfg.model.vision_model.variant,
        llm_variant=cfg.model.language_model.variant,
        _recursive_=False,
    )

    data_module.batch_size = 1
    data_module.num_workers = 0
    data_module.setup("fit")

    train_loader = data_module.train_dataloader()
    print("Getting one batch from train dataloader...")
    
    print(">>> about to call get_user_selected_batch", flush=True)
    batch = get_user_selected_batch(train_loader, TARGET_MEASUREMENT)
    print(">>> returned from get_user_selected_batch", flush=True)

    # DO NOT EDIT THIS 
    print("\n========= Batch Information =========")
    print("type(batch):", type(batch))
    run_id_bytes = batch.run_id[0].cpu().numpy().tolist()
    run_id_str = bytes([x for x in run_id_bytes if x != 0]).decode("utf-8")
    print("decoded run_id:", run_id_str)
    print("========= Batch Information =========")
    # DO NOT EDIT THIS 

    batch = move_to_cuda(batch)

    print("\nBuilding model...")
    model = hydra.utils.instantiate(
        cfg.model,
        cfg_data_module=cfg.data_module,
        processor=processor,
        cache_dir=cache_dir,
        _recursive_=False,
    )

    print(f"Loading checkpoint from {load_path}")
    if os.path.isdir(load_path):
        state_dict = get_fp32_state_dict_from_zero_checkpoint(load_path)
    else:
        state_dict = torch.load(load_path, map_location="cpu")

    # some checkpoints store weights under "state_dict"
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))

    model = model.cuda().eval()
    model.language_max_new_tokens = max_new_tokens
    model.language_force_max_tokens = True

    @torch.inference_mode()
    def teacher_call():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return model(batch)

    if os.environ.get("SIMLINGO_A40_TIMING") == "1":
        if torch.cuda.get_device_name(0) != "NVIDIA A40":
            raise RuntimeError("SIMLINGO_A40_TIMING requires an NVIDIA A40")
        smoke = os.environ.get("SIMLINGO_TIMING_SMOKE") == "1"
        warmup = 1 if smoke else 5
        repeats = 1 if smoke else 3
        model.predict_language = False
        print("Timing teacher vision only...", flush=True)
        vision = measure_cuda_event_latency(
            teacher_call, warmup=warmup, iterations=2 if smoke else 20, repeats=repeats
        )
        vision.pop("last_output")
        model.predict_language = True
        print("Timing teacher vision+language...", flush=True)
        combined = measure_cuda_event_latency(
            teacher_call, warmup=warmup, iterations=2 if smoke else 10, repeats=repeats
        )
        _speed_wps, _route, language = combined.pop("last_output")
        report = {
            "benchmark": "simlingo_teacher_a40_four_path_table",
            "smoke_test": smoke,
            "checkpoint": load_path,
            "sample_measurement": run_id_str,
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "timed_scope": "GPU-resident model inference; excludes data loading, preprocessing, transfer, PID, and CARLA",
            "timing_protocol": (
                "UniDriveVLA CUDA events; one warmup, one repeat (smoke)"
                if smoke else "UniDriveVLA CUDA events; five warmups, three repeats, median of repeat means"
            ),
            "max_new_tokens": max_new_tokens,
            "generation_protocol": "exactly max_new_tokens (EOS stopping disabled)",
            "generated_tokens": getattr(model, "last_generated_tokens", None),
            "generated_text": language[0] if language else "",
            "vision_only": vision,
            "vision_language": combined,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite {output_path}")
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return

    print("Profiling teacher efficiency...", flush=True)
    efficiency = measure_efficiency(
        teacher_call,
        modules=(model,),
        warmup=int(os.environ.get("SIMLINGO_PROFILE_WARMUP", "5")),
        iterations=int(os.environ.get("SIMLINGO_PROFILE_ITERATIONS", "20")),
        repeats=int(os.environ.get("SIMLINGO_PROFILE_REPEATS", "3")),
    )
    speed_wps, route, language = efficiency.pop("last_output")
    report = {
        "benchmark": "simlingo_teacher_vision_language_efficiency",
        "checkpoint": load_path,
        "profiled_path": "vision+language",
        "timed_scope": (
            "GPU-resident model inference only; excludes data loading, CPU preprocessing, "
            "host-to-device transfer, PID control, and CARLA"
        ),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "max_new_tokens": max_new_tokens,
        "generation_protocol": "exactly max_new_tokens (EOS stopping disabled)",
        "generated_tokens": getattr(model, "last_generated_tokens", None),
        "generated_text": language[0] if language else "",
        "sample_measurement": run_id_str,
        "efficiency": efficiency,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
