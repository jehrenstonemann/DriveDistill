import json
import os
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from simlingo_base_training.config import TrainConfig


@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(42)

    load_path = cfg.checkpoint
    assert load_path is not None, "Set checkpoint=/path/to/ckpt"

    # Load config from checkpoint's hydra dir
    ckpt_path = Path(load_path)
    if ckpt_path.is_dir():
        # DeepSpeed checkpoint directory
        hydra_cfg_path = ckpt_path.parent / ".hydra" / "config.yaml"
    else:
        hydra_cfg_path = ckpt_path.parent.parent / ".hydra" / "config.yaml"
    if hydra_cfg_path.exists():
        cfg = OmegaConf.load(hydra_cfg_path)

    # Eval settings
    cfg.gpus = 1
    cfg.data_module.batch_size = 1
    cfg.data_module.num_workers = 4
    cfg.data_module.use_commentary = True
    cfg.data_module.predict = True

    # Disable augmentation
    cfg.data_module.img_shift_augmentation = False
    cfg.data_module.img_augmentation = False
    cfg.data_module.image_enhancing = False

    print(f"Checkpoint: {load_path}")
    print(f"Config hydra dir: {hydra_cfg_path}")

    model = hydra.utils.instantiate(
        cfg.model,
        _recursive_=False,
    )

    # Load checkpoint
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

    if os.path.isdir(load_path):
        state_dict = get_fp32_state_dict_from_zero_checkpoint(load_path)
        # Strip module. prefix
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    else:
        ckpt = torch.load(load_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

    # Load into model
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Build data module
    from simlingo_base_training.dataloader.datamodule import DataModule

    data_module = DataModule(**cfg.data_module)
    data_module.setup()
    data_module.predict = True

    print(f"Predict dataset size: {len(data_module.predict_dataset)}")

    # Run predict
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision=cfg.precision,
    )
    trainer.predict(model, data_module)

    # Eval metrics
    preds_file = "language_preds.json"
    if os.path.exists(preds_file):
        with open(preds_file) as f:
            preds = json.load(f)

        pred_texts = [p[0] for p in preds]
        gt_texts = [p[1] for p in preds]

        from simlingo_training.eval_metrics import evaluation_suit
        evaluator = evaluation_suit()
        for pred, gt in zip(pred_texts, gt_texts):
            evaluator.forward(pred, gt)

        results = evaluator.evaluation()
        print("=" * 50)
        print("Language eval results:")
        for k, v in results.items():
            print(f"  {k}: {v}")

        results_file = preds_file.replace(".json", "_metrics.json")
        with open(results_file, "w") as f:
            json.dump(results, f, indent=4)
        print(f"Saved to {results_file}")


if __name__ == "__main__":
    main()
