import os
import time
import numpy as np
import hydra
import pytorch_lightning as pl
import torch
from transformers import AutoProcessor, AutoTokenizer
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from simlingo_training.config import TrainConfig

# use None when you don't want to specify a measurement
TARGET_MEASUREMENT = "/u/xhuang10/code/simlingo/database/simlingo/data/simlingo/lb1_split/routes_training/ControlLoss/Town05_Rep0_Town05_Scenario1_0_route0_01_11_09_29_21/measurements/0164.json.gz"
# TARGET_MEASUREMENT = None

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

    # Change this to your actual downloaded checkpoint
    load_path = "/u/xhuang10/code/simlingo/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"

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

    print("Warmup...")
    with torch.no_grad():
        for _ in range(5):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _ = model(batch)
        torch.cuda.synchronize()

    print("Timing...")
    times_ms = []
    with torch.no_grad():
        for i in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _ = model(batch)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            dt = (t1 - t0) * 1000
            times_ms.append(dt)
            print(f"iter {i+1:02d}: {dt:.2f} ms")

    times_ms = np.array(times_ms)
    print("\n===== SimLingo Inference Timing =====")
    print(f"mean: {times_ms.mean():.2f} ms")
    print(f"std : {times_ms.std():.2f} ms")
    print(f"p50 : {np.percentile(times_ms, 50):.2f} ms")
    print(f"p95 : {np.percentile(times_ms, 95):.2f} ms")
    print(f"min : {times_ms.min():.2f} ms")
    print(f"max : {times_ms.max():.2f} ms")


if __name__ == "__main__":
    main()