"""Run a trained RT-VLA checkpoint and write nuScenes trajectory JSON."""

import argparse
import json
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf


def _move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_move(item, device) for item in value))
    if isinstance(value, (tuple, list)):
        return type(value)(_move(item, device) for item in value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Resolved .hydra/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.data_module.teacher_cache_required = False
    cfg.data_module.teacher_cache_dir = None
    cfg.data_module.predict_split = args.split
    # The trained checkpoint is authoritative.  Do not require the optional
    # stage-0 initialization path recorded in the training Hydra config.
    cfg.model.student_ckpt = ""
    cfg.model.teacher_seed_path = ""
    cfg.model.allow_random_seeds = True
    model = hydra.utils.instantiate(cfg.model)
    state = torch.load(args.checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    data_module = hydra.utils.instantiate(cfg.data_module)
    data_module.setup("predict")
    predictions = {}
    with torch.inference_mode():
        for batch in data_module.predict_dataloader():
            tokens = batch["metadata"]["sample_token"]
            batch = _move(batch, device)
            trajectory = model(batch["student"])["trajectory"].cpu().float()
            for token, points in zip(tokens, trajectory):
                predictions[token] = points.tolist()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(predictions), encoding="utf-8")
    print(f"wrote {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
