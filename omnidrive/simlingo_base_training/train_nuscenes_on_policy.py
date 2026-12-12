"""Iterative student rollout -> teacher relabel -> student KL optimization.

Separate subprocesses release GPU memory between the two Python environments.
This is refreshed once per round, not online teacher inference per batch.
"""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class TimeBudgetReached(RuntimeError):
    pass


def compose_config(env):
    import hydra
    # ConfigStore registration must also happen in this standalone process.
    from simlingo_base_training.config import TrainConfig  # noqa: F401
    with hydra.initialize_config_dir(config_dir=str(Path(env["REPO_ROOT"]) / "simlingo_base_training/config"), version_base="1.1"):
        return hydra.compose(config_name="config", overrides=[
            "experiment=nuscenes_language_on_policy", f"output_root={env['OUTPUT_ROOT']}",
        ])


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def run_rounds(cfg, root, bootstrap, total_epochs, refresh_epochs, env, run=subprocess.run):
    from omegaconf import OmegaConf

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    source = Path(bootstrap).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if total_epochs < 1 or refresh_epochs < 1:
        raise ValueError("epochs and refresh epochs must be positive")
    settings = {"bootstrap": str(source), "epochs": total_epochs, "refresh_epochs": refresh_epochs,
                "model": OmegaConf.to_yaml(cfg.model) if "model" in cfg else "",
                "environment": {key: env.get(key) for key in (
                    "LANGUAGE_KL_WEIGHT", "LANGUAGE_CE_WEIGHT", "LANGUAGE_KL_WARMUP_FRACTION",
                    "NUSCENES_MANIFEST_DIR", "NUSCENES_LANGUAGE_TOKENIZER", "TEACHER_CHECKPOINT",
                    "TOPK", "SMOKE_TEST", "SMOKE_SAMPLES")}}
    settings_path = root / "policy_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("on-policy configuration changed during continuation")
    atomic_json(settings_path, settings)
    repo = Path(env["REPO_ROOT"])
    student = sys.executable
    teacher = env["TEACHER_PYTHON"]
    teacher_repo = env["OMNIDRIVE_REPO"]
    completed = 0
    round_index = 0
    started = time.monotonic()
    budget = int(env.get("ON_POLICY_TIME_BUDGET_SECONDS", "0"))
    # Also cap older queued submissions that exported the previous 46h budget.
    if budget and env.get("SLURM_JOB_ID"):
        budget = min(budget, 79200)
    if budget and env.get("SLURM_JOB_END_TIME"):
        budget = max(1, min(budget, int(env["SLURM_JOB_END_TIME"]) - int(time.time()) - 600))

    def phase(command, phase_env, marker):
        if marker.is_file():
            return
        if budget:
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeBudgetReached()
            try:
                run(command, env=phase_env, check=True, timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise TimeBudgetReached() from exc
        else:
            run(command, env=phase_env, check=True)
        atomic_json(marker, {"completed": True})

    while completed < total_epochs:
        round_dir = root / f"round_{round_index:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        cache = round_dir / "teacher_logits"
        config_path = round_dir / "rollout_config.yaml"
        # Do not require last round's logits during student generation.
        OmegaConf.save(cfg, config_path)
        identity = {"source_checkpoint": str(source), "source_size": source.stat().st_size,
                    "source_mtime_ns": source.stat().st_mtime_ns, "round": round_index}
        identity_path = round_dir / "source.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError(f"source checkpoint changed for {round_dir}; refusing stale rollouts")
        atomic_json(identity_path, identity)
        epochs = min(refresh_epochs, total_epochs - completed)
        done = round_dir / "round_complete.json"
        if done.is_file():
            if json.loads(done.read_text())["epochs"] != epochs:
                raise ValueError("refresh/total epochs changed during resumed run")
            source = round_dir / "training/checkpoints/last.ckpt"
            if not source.is_file():
                raise FileNotFoundError(source)
            completed += epochs
            round_index += 1
            continue
        for split in ("train", "val"):
            responses = round_dir / f"rollout_{split}.jsonl"
            rollout = [student, "-m", "simlingo_base_training.eval_nuscenes_language",
                       "--config", str(config_path), "--checkpoint", str(source),
                       "--output", str(responses), "--split", split, "--rollout-only"]
            if env.get("SMOKE_TEST") == "1":
                rollout += ["--max-samples", env.get("SMOKE_SAMPLES", "2")]
            phase(rollout, env, round_dir / f"rollout_{split}.done.json")
            args = [teacher, "-m", "simlingo_base_training.cache_omnidrive_language_logits",
                    "--omnidrive-repo", teacher_repo, "--checkpoint",
                    env["TEACHER_CHECKPOINT"],
                    "--data-root", env["NUSCENES_ROOT"], "--manifest",
                    str(Path(env["NUSCENES_MANIFEST_DIR"]) / f"{split}.jsonl"),
                    "--language-root", env["OMNIDRIVE_VQA_ROOT"],
                    "--tokenizer", env["NUSCENES_LANGUAGE_TOKENIZER"],
                    "--output-dir", str(cache), "--responses", str(responses),
                    "--topk", env.get("TOPK", "64")]
            if env.get("SMOKE_TEST") == "1":
                args += ["--max-samples", env.get("SMOKE_SAMPLES", "2")]
            teacher_env = dict(env, PYTHONNOUSERSITE="1", PYTHONPATH=f"{repo}:{teacher_repo}")
            phase(args, teacher_env, round_dir / f"teacher_{split}.done.json")
            phase(args + ["--check-only"], teacher_env, round_dir / f"check_{split}.done.json")
        train_env = dict(env, NUSCENES_LANGUAGE_TEACHER_CACHE=str(cache),
                         NUSCENES_LANGUAGE_INIT_CKPT=str(source))
        command = [student, "-m", "simlingo_base_training.train_nuscenes_language",
                   "experiment=nuscenes_language_on_policy", f"hydra.run.dir={round_dir / 'training'}",
                   f"output_root={env.get('OUTPUT_ROOT', root.parent.parent)}",
                   f"max_epochs={epochs}", f"wandb_name={root.name}_round_{round_index:03d}",
                   f"model.language_kl_total_epochs={total_epochs}",
                   f"model.language_kl_completed_epochs={completed}",
                   f"model.language_kl_weight={env.get('LANGUAGE_KL_WEIGHT', '0.1')}",
                   f"model.language_ce_weight={env.get('LANGUAGE_CE_WEIGHT', '1.0')}",
                   f"model.language_kl_warmup_fraction={env.get('LANGUAGE_KL_WARMUP_FRACTION', '0.1')}",
                   "data_module.language_teacher_cache_required=true"]
        if env.get("SMOKE_TEST") == "1":
            command += ["data_module.batch_size=2", "data_module.num_workers=0",
                        f"data_module.max_samples={env.get('SMOKE_SAMPLES', '2')}",
                        "limit_train_batches=1", "limit_val_batches=1", "enable_wandb=false"]
        resume_path = round_dir / "training/checkpoints/last.ckpt"
        if resume_path.is_file():
            command += ["resume=true", f"resume_path={resume_path}"]
        phase(command, train_env, round_dir / "training.done.json")
        source = round_dir / "training/checkpoints/last.ckpt"
        if not source.is_file():
            raise RuntimeError(f"round completed without checkpoint: {source}")
        atomic_json(done, {"epochs": epochs})
        completed += epochs
        round_index += 1
    # Keep the established train-then-eval interface and avoid copying 1 GiB weights.
    for link, target in ((root / "checkpoints", source.parent.resolve()),
                         (root / ".hydra", (source.parent.parent / ".hydra").resolve())):
        if link.is_symlink():
            if link.resolve() != target:
                raise ValueError(f"unexpected final link: {link}")
        elif link.exists():
            raise ValueError(f"refusing to overwrite {link}")
        else:
            link.symlink_to(target, target_is_directory=True)
    atomic_json(root / "completed.json", {"epochs": completed, "rounds": round_index,
                                          "last_checkpoint": str(source)})


def main():
    env = dict(os.environ)
    repo = Path(__file__).resolve().parents[1]
    env.setdefault("REPO_ROOT", str(repo))
    env.setdefault("OUTPUT_ROOT", str(repo))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo), env.get("PYTHONPATH")]))
    required = ("TEACHER_PYTHON", "OMNIDRIVE_REPO", "TEACHER_CHECKPOINT",
                "NUSCENES_ROOT", "NUSCENES_MANIFEST_DIR", "OMNIDRIVE_VQA_ROOT",
                "NUSCENES_LANGUAGE_TOKENIZER", "NUSCENES_STAGE1_CKPT",
                "OMNIDRIVE_TEACHER_CACHE", "ON_POLICY_INIT_CKPT")
    missing = [name for name in required if not env.get(name)]
    if missing:
        raise ValueError("Set required environment variables: " + ", ".join(missing))
    cfg = compose_config(env)
    epochs = int(env.get("ON_POLICY_EPOCHS", cfg.on_policy_epochs))
    if env.get("SMOKE_TEST") == "1":
        epochs = int(env.get("ON_POLICY_EPOCHS", "2"))
        cfg.data_module.num_workers = 0
        cfg.data_module.batch_size = 2
    name = env.get("TRAIN_RUN_NAME", datetime.datetime.now().strftime("onpolicy_%Y_%m_%d_%H_%M_%S"))
    root = Path(env["OUTPUT_ROOT"]) / "outputs" / f"{name}_omnidrive_nuscenes_language"
    try:
        run_rounds(cfg, root, env["ON_POLICY_INIT_CKPT"], epochs,
                   int(env.get("ON_POLICY_REFRESH_EPOCHS", "1")), env)
    except TimeBudgetReached:
        print("Time budget reached; saved phases will be reused on continuation", flush=True)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
