"""Driving ablations: one preparation/cache, sequential train -> last.ckpt eval.

Planning, cache seals and image extraction use stdlib only. No job submission.
"""
import argparse
import contextlib
import datetime
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
from stat import S_ISREG
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"gt": (), "gt_visual": ("vision",), "gt_carrier": ("carrier",),
            "gt_state": ("state",), "gt_teacher_trajectory": ("waypoint",),
            "gt_all": ("vision", "carrier", "state", "waypoint")}
FIELDS = {"gt": "gt_trajectory_weight", "vision": "vision_weight", "carrier": "carrier_weight",
          "state": "state_weight", "waypoint": "teacher_trajectory_weight"}
LEDGER = Path("/projects/bgpb/zhua/TRAINING_RUNS.md")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def ledger(message):
    with LEDGER.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write("\n- " + now() + " [OmniDrive driving ablation] " + message + "\n")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights(name, config):
    if name not in VARIANTS:
        raise ValueError("Unknown experiment: " + name)
    result = {key: 0.0 for key in FIELDS}
    for key in ("gt", *VARIANTS[name]):
        value = float(config["loss_weights"][key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Selected loss weight must be positive: " + key)
        result[key] = value
    return result


def choose_manifest(records, count):
    """Keep real predecessors, not a random subset with broken history."""
    selected = [r for r in records if all(r["future_mask"])][:count]
    if len(selected) < count:
        raise ValueError("Not enough full-future smoke records")
    lookup = {r["token"]: r for r in records}
    tokens = {r["token"] for r in selected}
    for record in selected:
        cursor = record
        for _ in range(2):
            previous = lookup.get(cursor.get("prev"))
            if previous is None or previous["scene_token"] != record["scene_token"]:
                break
            tokens.add(previous["token"])
            cursor = previous
    return [r for r in records if r["token"] in tokens]


def image_paths(records):
    lookup = {r["token"]: r for r in records}
    paths = set()
    for current in records:
        if not all(current["future_mask"]):
            continue
        cursor = current
        for _ in range(3):
            for camera in cursor["cameras"].values():
                path = Path(camera["filename"])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Unsafe camera path: " + str(path))
                paths.add(str(path))
            previous = lookup.get(cursor.get("prev"))
            if previous is None or previous["scene_token"] != current["scene_token"]:
                break
            cursor = previous
    return paths


def cache_identity(config, manifest):
    checkpoint = Path(config["teacher_checkpoint"])
    stat = checkpoint.stat()
    native = Path(config["teacher_repo"])/"projects/mmdet3d_plugin/models"
    sources = ["detectors/petr3d.py", "dense_heads/streampetr_head.py", "dense_heads/petr_head_map.py",
               "dense_heads/llava_arch.py", "dense_heads/llava_llama.py"]
    return {"version": 2, "checkpoint": str(checkpoint), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "manifest_sha256": sha(manifest),
            "query_seed_sha256": sha(config["teacher_seed_path"]),
            "native_sources_sha256": {name: sha(native/name) for name in sources},
            "native_config_sha256": sha(Path(config["teacher_repo"])/config["teacher_config"]),
            "adapter_sha256": sha(ROOT/"simlingo_base_training/nuscenes/teacher.py"),
            "worker_sha256": hashlib.sha256((sha(ROOT/"simlingo_base_training/omnidrive_ablation_cache.py") +
                                             sha(ROOT/"simlingo_base_training/planning_recovery.py")).encode()).hexdigest(),
            "carrier_precision": "native_unquantized"}


def cache_capabilities(root, records, identity):
    """Audit payload stats once for all loss combinations, not once per case."""
    unavailable = dict(features=False, vision=False, planning=False)
    path = Path(root)/"index.json"
    if not path.is_file():
        return unavailable
    value = json.loads(path.read_text())
    if value.get("identity") != identity:
        return unavailable
    capabilities = dict(features=True, vision=True, planning=True)
    def audit(record):
        if not all(record["future_mask"]):
            return True, True, True
        token = record["token"]
        entry = value.get("entries", {}).get(token, {})
        file = Path(root)/token[:2]/(token+".pt")
        try:
            stat = file.stat()
        except FileNotFoundError:
            return False, False, False
        if not S_ISREG(stat.st_mode):
            return False, False, False
        if (entry.get("size"), entry.get("mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
            return False, False, False
        if entry.get("sample_token") != token or not entry.get("features_valid"):
            return False, False, False
        return True, bool(entry.get("vision_valid")), bool(entry.get("plan_valid"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for features, vision, planning in pool.map(audit, records):
            capabilities["features"] &= features
            capabilities["vision"] &= vision
            capabilities["planning"] &= planning
    return capabilities


def verified_source_identity(source, identity):
    old = json.loads((source/"index.json").read_text())["identity"]
    approved = {
        "f57def433b327b86a2fcf5d8d78e8bec96304d62533f5d251e3c878f300f29c6",
        # Audited three-attempt recovery worker: same perception/teacher,
        # 23929 valid native plans; new worker only extends invalid-plan retries.
        "32cc576acd6da4d32dad2183029ea24aea2d1574253accb16dd5fc6dd0face84",
        identity["worker_sha256"],
    }
    if old.get("worker_sha256") not in approved:
        raise ValueError("Unaudited source worker: refusing cache migration")
    if {k:v for k,v in old.items() if k != "worker_sha256"} != {k:v for k,v in identity.items() if k != "worker_sha256"}:
        raise ValueError("Teacher/source/seed/manifest mismatch: refusing cache migration")
    return old


def resolve_cache(config, manifest, reuse=True, features_only=False):
    identity = cache_identity(config, manifest)
    if config.get("expected_cache_identity") and config["expected_cache_identity"] != identity:
        raise ValueError("Submitted teacher/cache source identity changed; refusing incompatible run")
    root = Path(config["cache_root"])/hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    source = config.get("reuse_cache_from")
    if source and features_only:
        # Read-only original feature snapshot, isolated from concurrent plan writes.
        source = Path(source)
        return source, verified_source_identity(source, identity)
    if source and reuse:
        import_verified_cache(Path(source), root, identity)
    return root, identity


def import_verified_cache(source, destination, identity):
    """Reuse audited v2 native targets after a planning-only worker fix.

    Hard links save space; all subsequent payload writes use atomic replacement,
    so the original failed run's cache is preserved unchanged.
    """
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/"production.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination/"index.json").exists():
            value = json.loads((destination/"index.json").read_text())
            if value["identity"] != identity:
                raise ValueError("Destination cache identity mismatch")
            return
        original = json.loads((source/"index.json").read_text())
        old = verified_source_identity(source, identity)
        tokens = original["entries"]
        for token in tokens:
            if not token or any(c not in "0123456789abcdef" for c in token):
                raise ValueError("Unsafe cache token")
        for prefix in {token[:2] for token in tokens}:
            (destination/prefix).mkdir(exist_ok=True)
        def link_payload(item):
            token, entry = item
            relative = Path(token[:2])/(token+".pt")
            current = source/relative
            stat = current.stat()
            if not S_ISREG(stat.st_mode) or (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                raise ValueError("Source cache seal mismatch: " + token)
            target = destination/relative
            try:
                os.link(current, target)
            except FileExistsError:
                if not os.path.samefile(current, target):
                    raise ValueError("Unexpected destination payload before migration: " + token)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(link_payload, tokens.items()):
                pass
        save(destination/"index.json", {"identity": identity, "entries": original["entries"]})
        save(destination/"reuse_provenance.json", {"source": str(source), "source_identity": old,
             "new_identity": identity, "payloads": len(original["entries"]), "method": "atomic-replace-safe hardlinks", "at": now()})


def supports(capabilities, vision, planning):
    return capabilities["features"] and (not vision or capabilities["vision"]) and (not planning or capabilities["planning"])


def cache_ready(root, records, identity, vision, planning):
    return supports(cache_capabilities(root, records, identity), vision, planning)


def mapped_libraries(pid):
    try:
        lines = Path("/proc/%d/maps" % pid).read_text().splitlines()
    except OSError:
        return []
    paths = set()
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) == 6:
            path = fields[5]
            if path.startswith("/projects/") and ".so" in Path(path).name and not path.endswith(" (deleted)"):
                paths.add(path)
    return sorted(paths)


def run_process(command, report, stdout=None, prefetch=True):
    """Warm already-mapped project libraries in parallel, without copying files.

    Lustre demand paging of large CUDA/CPU .so files can dominate cold starts.
    Reading existing mappings sequentially avoids many tiny synchronous reads.
    This is optional and does not change the command, model, or imports.
    """
    from concurrent.futures import ThreadPoolExecutor
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=subprocess.STDOUT)
    def read_library(path):
        size = 0
        try:
            with open(path, "rb", buffering=0) as stream:
                while True:
                    block = stream.read(8 * 1024 * 1024)
                    if not block:
                        break
                    size += len(block)
            return dict(path=path, bytes=size)
        except OSError as error:
            # An optional optimization must not turn a valid run into failure.
            return dict(path=path, bytes=size, error=str(error))
    def read_framework(directory):
        files = size = 0
        for path in directory.rglob("*"):
            if path.suffix in (".py", ".pyc"):
                result = read_library(str(path))
                files += "error" not in result
                size += result["bytes"]
        return dict(files=files, bytes=size)
    futures, metadata, frameworks, seen = [], [], [], set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        # pkg_resources/importlib metadata may otherwise scan hundreds of
        # distributions serially over Lustre. Warm only this project's env.
        prefix = Path(command[0]).parent.parent
        if prefetch and str(prefix).startswith("/projects/"):
            for site in prefix.glob("lib/python*/site-packages"):
                for directory in site.glob("*.dist-info"):
                    for name in ("METADATA", "entry_points.txt", "top_level.txt"):
                        metadata.append(pool.submit(read_library, str(directory/name)))
                # Lightning imports these packages eagerly. Parallel read-only
                # warming avoids serial source/bytecode metadata waits on Lustre.
                for package in ("torchmetrics", "timm", "pytorch_lightning", "lightning_fabric"):
                    frameworks.append(pool.submit(read_framework, site/package))
        while process.poll() is None:
            if prefetch:
                for path in mapped_libraries(process.pid):
                    if path not in seen:
                        seen.add(path)
                        futures.append(pool.submit(read_library, path))
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        results = [future.result() for future in futures]
        metadata_results = [future.result() for future in metadata]
        framework_results = [future.result() for future in frameworks]
    save(report, dict(enabled=bool(prefetch), pid=process.pid, returncode=process.returncode,
                      seconds=time.perf_counter()-started, libraries=results,
                      metadata_files_read=sum("error" not in result for result in metadata_results),
                      metadata_bytes=sum(result["bytes"] for result in metadata_results),
                      framework_files_read=sum(result["files"] for result in framework_results),
                      framework_bytes=sum(result["bytes"] for result in framework_results)))
    return subprocess.CompletedProcess(command, process.returncode)


def prepare_images(config, manifest_dir, root, run):
    started = time.perf_counter()
    root = Path(root).resolve()
    # Never put extracted SQFS data on project/home storage.
    if Path("/tmp") not in root.parents or root == Path("/tmp"):
        raise ValueError("Extraction root must be a dedicated directory below /tmp")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("v1.0-trainval", "maps"):
        target = (Path(config["metadata_root"])/name).resolve()
        if not target.exists():
            raise FileNotFoundError(target)
        link = root/name
        if link.exists() or link.is_symlink():
            if link.resolve() != target:
                raise ValueError("Unexpected metadata path: " + str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    paths = set()
    for split in ("train", "val"):
        paths.update(image_paths(rows(Path(manifest_dir)/(split+".jsonl"))))
    missing = sorted(p for p in paths if not (root/p).is_file())
    if missing:
        listing = run/"missing_images.txt"
        listing.write_text("\n".join(missing)+"\n")
        for index in range(1, int(config["sqfs_count"])+1):
            source = Path(config["sqfs_root"])/("p%d.squashfs" % index)
            command = ["unsquashfs", "-f", "-no-progress", "-processors", str(config["extract_threads"]),
                       "-d", str(root), "-ef", str(listing), str(source)]
            with (run/"extract.log").open("a") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    absent = [p for p in paths if not (root/p).is_file()]
    if absent:
        raise FileNotFoundError("Images still missing after extraction: " + str(absent[:3]))
    save(run/"extraction.json", {"root": str(root), "required": len(paths), "missing_before": len(missing),
                                 "seconds": time.perf_counter()-started})


def training_config(config, smoke):
    training = dict(config["training"])
    if smoke:
        training.update(max_epochs=1, batch_size=config["smoke"]["batch_size"], num_workers=0,
                        checkpoint_save_top_k=0)
    return training


def validate_config(config, smoke):
    training = training_config(config, smoke)
    for name in ("max_epochs", "batch_size", "accumulate_grad_batches", "checkpoint_every_n_epochs"):
        if type(training[name]) is not int or training[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if type(training["num_workers"]) is not int or training["num_workers"] < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if type(training["checkpoint_save_top_k"]) is not int or training["checkpoint_save_top_k"] < -1:
        raise ValueError("checkpoint_save_top_k must be -1 or nonnegative")
    for name in ("lr", "vision_lr", "weight_decay"):
        value = float(training[name])
        if not math.isfinite(value) or value < 0 or (name != "weight_decay" and value == 0):
            raise ValueError("Invalid optimizer parameter: " + name)
    if not 0 <= float(training["waypoint_ramp_fraction"]) <= 1:
        raise ValueError("waypoint_ramp_fraction must be within [0,1]")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("seeds must be distinct uint32 integers")
    for name in ("teacher_batch_size", "extract_threads", "sqfs_count"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if smoke and config["smoke"]["samples_per_split"] < training["batch_size"]:
        raise ValueError("Smoke samples_per_split must cover at least one full training batch")


def overrides(request, name, seed, output):
    config = request["config"]
    training = training_config(config, request["smoke"])
    loss = weights(name, config)
    kd = any(loss[k] > 0 for k in VARIANTS["gt_all"])
    values = {"experiment": "distill_omnidrive_nuscenes", "hydra.run.dir": str(output),
        "hydra.job.chdir": True, "name": "ablation_"+name, "seed": seed,
        "gpus": 1, "strategy": "auto", "enable_wandb": False,
        "model.teacher_seed_path": config["teacher_seed_path"], "model.student_ckpt": "",
        "model.allow_random_seeds": False, "model.strict_teacher_targets": True,
        "data_module.data_root": request["data_root"], "data_module.manifest_dir": request["manifest_dir"],
        "data_module.teacher_cache_dir": request["cache_dir"] if kd else None,
        "data_module.teacher_cache_required": kd, "data_module.val_teacher_cache_required": False}
    for key, value in training.items():
        target = ("data_module."+key if key in ("batch_size", "num_workers") else
                  "model."+key if key in ("lr", "vision_lr", "weight_decay", "waypoint_ramp_fraction") else key)
        values[target] = value
    values.update({"model."+FIELDS[key]: value for key, value in loss.items()})
    # The new optional data-module argument is not in the baseline experiment.
    return [("+" if key == "data_module.val_teacher_cache_required" else "")+key+"="+
            ("null" if value is None else str(value).lower() if isinstance(value, bool) else
             json.dumps(value) if isinstance(value, str) else str(value)) for key, value in values.items()]


def ensure_cache(config, request_file, cache_dir, records, identity, needed, run):
    if not needed:
        return dict(features=False, vision=False, planning=False)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Separate suite directories may share targets. Serialize cache production,
    # then recheck readiness so a waiting launcher does not redo the work.
    with (cache_dir/"production.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        capabilities = cache_capabilities(cache_dir, records, identity)
        if supports(capabilities, "vision" in needed, "waypoint" in needed):
            return capabilities
        with (run/"cache.log").open("a") as log:
            completed = run_process([config["teacher_python"], "-u", "-m",
                "simlingo_base_training.omnidrive_ablation_cache", "--request", str(request_file)],
                run/"teacher_library_prefetch.json", stdout=log,
                prefetch=config.get("prefetch_shared_libraries", True))
        if completed.returncode:
            ledger("CACHE worker failed exit=%d; see %s" % (completed.returncode, run/"cache.log"))
        return cache_capabilities(cache_dir, records, identity)


def invoke(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module, *arguments]
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = previous


def student_worker(request):
    import torch
    from simlingo_base_training.nuscenes.metrics import NuScenesPlanningEvaluator, load_predictions
    evaluator = None
    root = Path(request["run_dir"])
    results = []
    for seed in request["config"]["seeds"]:
        for name in request["experiments"]:
            output = root/("seed%d_" % seed + name)
            status_path = output/"ablation_status.json"
            if status_path.exists() and json.loads(status_path.read_text()).get("status") == "complete":
                results.append(json.loads(status_path.read_text()))
                continue
            output.mkdir(parents=True, exist_ok=True)
            status = {"experiment": name, "seed": seed, "weights": weights(name, request["config"]),
                "started_at": now(), "pid": os.getpid(), "status": "running", "output": str(output)}
            save(status_path, status)
            if name in request.get("blocked_experiments", {}):
                status.update(status="blocked", error=request["blocked_experiments"][name])
                save(status_path, status)
                ledger("BLOCKED %s seed=%s: %s" % (name, seed, status["error"]))
                results.append(status)
                continue
            args = overrides(request, name, seed, output)
            checkpoint = output/"checkpoints/last.ckpt"
            if checkpoint.exists():
                args += ["resume=true", "resume_path="+str(checkpoint)]
            ledger("START %s seed=%s PID=%s command=%s output=%s; real nuScenes%s" %
                   (name, seed, os.getpid(), json.dumps(args), output, " small-data smoke" if request["smoke"] else ""))
            started = time.perf_counter()
            print("Starting %s seed=%s; log=%s" % (name, seed, output/"train_eval.log"), flush=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                with (output/"train_eval.log").open("a", buffering=1) as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        status["stage"] = "training"
                        save(status_path, status)
                        phase = time.perf_counter()
                        invoke("simlingo_base_training.train_omnidrive_nuscenes", args)
                        status["train_seconds"] = time.perf_counter()-phase
                        if not checkpoint.is_file():
                            raise FileNotFoundError("Successful train did not save last.ckpt")
                        # Verify Hydra resolved precisely the intended five loss weights.
                        from omegaconf import OmegaConf
                        actual = OmegaConf.load(output/".hydra/config.yaml")
                        for key, value in status["weights"].items():
                            if float(actual.model[FIELDS[key]]) != value:
                                raise ValueError("Resolved loss weight mismatch: "+key)
                        gc.collect()
                        torch.cuda.empty_cache()
                        predictions = output/"predictions_val.json"
                        status["stage"] = "prediction"
                        save(status_path, status)
                        phase = time.perf_counter()
                        invoke("simlingo_base_training.predict_nuscenes", ["--config", str(output/".hydra/config.yaml"),
                            "--checkpoint", str(checkpoint), "--output", str(predictions)])
                        status["prediction_seconds"] = time.perf_counter()-phase
                        status["stage"] = "metrics"
                        save(status_path, status)
                        phase = time.perf_counter()
                        if evaluator is None:
                            evaluation = request["config"]["evaluation"]
                            evaluator = NuScenesPlanningEvaluator(request["data_root"], "v1.0-trainval",
                                str(Path(request["manifest_dir"])/"val.jsonl"),
                                collision=evaluation["collision"], boundary=evaluation["boundary"], require_complete=True)
                        metrics = evaluator.evaluate(load_predictions(str(predictions)))
                        status["metrics_seconds"] = time.perf_counter()-phase
                        save(output/"metrics_val.json", metrics)
                        status.update(status="complete", stage="complete", metrics=metrics, checkpoint=str(checkpoint))
                if request["smoke"] and not request["config"]["smoke"]["keep_checkpoints"]:
                    # Only this new smoke run's own last checkpoint is disposable.
                    checkpoint.unlink()
                    status["checkpoint_removed_after_smoke_eval"] = True
            except (Exception, SystemExit) as exc:
                import traceback
                with (output/"train_eval.log").open("a") as log:
                    traceback.print_exc(file=log)
                status.update(status="failed", error=str(exc))
            status.update(seconds=time.perf_counter()-started, ended_at=now())
            if torch.cuda.is_available():
                status["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
            save(status_path, status)
            print("%s: %s (%.3fs), output=%s" % (name, status["status"], status["seconds"], output), flush=True)
            ledger("END %s seed=%s %s seconds=%.3f; metrics=%s" %
                   (name, seed, status["status"], status["seconds"], output/"metrics_val.json"))
            results.append(status)
            save(root/"summary.json", results)
            gc.collect()
            torch.cuda.empty_cache()
    save(root/"summary.json", results)
    if any(r["status"] != "complete" for r in results):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT/"ablation_configs/omnidrive_driving.json"))
    parser.add_argument("--experiments", default=",".join(VARIANTS))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument("--data-root")
    parser.add_argument("--resume", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--cache-only", action="store_true", help="Prepare shared targets without student training")
    stage.add_argument("--require-cache", action="store_true", help="Fail rather than generate missing teacher targets")
    parser.add_argument("--student-worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.student_worker:
        return student_worker(json.loads(Path(args.student_worker).read_text()))
    config = json.loads(Path(args.config).read_text())
    validate_config(config, args.smoke)
    experiments = args.experiments.split(",")
    matrix = {name: weights(name, config) for name in experiments}
    if len(set(experiments)) != len(experiments):
        parser.error("Duplicate experiment")
    if args.plan:
        print(json.dumps({"matrix": matrix, "training": training_config(config, args.smoke), "smoke": args.smoke,
            "teacher_cache_once": True, "teacher_train_split_only": True, "eval_checkpoint": "last.ckpt",
            "auto_submit": False}, indent=2))
        return
    if not Path(config["teacher_seed_path"]).is_file():
        raise FileNotFoundError("Shared teacher query seeds missing")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run = Path(args.run_dir or str(Path(config["output_root"])/(("smoke_" if args.smoke else "suite_")+stamp))).resolve()
    existing = run.exists()
    if existing and not args.resume:
        raise FileExistsError("Choose a new run directory or explicitly --resume")
    run.mkdir(parents=True, exist_ok=True)
    lock = (run/"suite.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_dir = Path(config["manifest_dir"])
    if args.smoke:
        manifest_dir = run/"manifests"
        manifest_dir.mkdir(exist_ok=True)
        for split in ("train", "val"):
            selected = choose_manifest(rows(Path(config["manifest_dir"])/(split+".jsonl")), config["smoke"]["samples_per_split"])
            (manifest_dir/(split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in selected))
    needed = set(k for loss in matrix.values() for k, value in loss.items() if k != "gt" and value > 0)
    cache_dir, identity = resolve_cache(config, manifest_dir/"train.jsonl", features_only=args.require_cache and "waypoint" not in needed)
    data_root = Path(args.data_root or ("/tmp/omnidrive_ablation_"+run.name))
    request = dict(config=config, experiments=experiments, smoke=args.smoke, run_dir=str(run),
                   manifest_dir=str(manifest_dir), cache_dir=str(cache_dir), data_root=str(data_root), identity=identity)
    request_file = run/"request.json"
    if request_file.exists() and json.loads(request_file.read_text()) != request:
        raise ValueError("Resume request/configuration changed")
    save(request_file, request)
    save(run/"launch.json", {"node": socket.gethostname(), "pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID"),
                            "started_at": now(), "matrix": matrix})
    ledger("SUITE START PID=%d node=%s request=%s (no sbatch submission)" % (os.getpid(), socket.gethostname(), request_file))
    print("Run directory:", run, flush=True)
    records = rows(manifest_dir/"train.jsonl")
    existing_capabilities = cache_capabilities(cache_dir, records, identity)
    preparation_manifest = manifest_dir
    if args.cache_only and existing_capabilities["features"] and ("vision" not in needed or existing_capabilities["vision"]):
        # Planning reconstruction reads existing carriers, not 174k raw images.
        # Only the native-vs-reconstructed context probe needs its first frame.
        preparation_manifest = run/"probe_manifests"
        preparation_manifest.mkdir(exist_ok=True)
        first = next(r for r in records if all(r["future_mask"]))
        (preparation_manifest/"train.jsonl").write_text(json.dumps(first)+"\n")
        (preparation_manifest/"val.jsonl").write_text("")
    with (run/"prepare.log").open("a") as log, contextlib.redirect_stdout(log):
        # Child extraction output is explicitly redirected too.
        with contextlib.redirect_stderr(log):
            prepare_images(config, preparation_manifest, data_root, run)
    if args.require_cache:
        capabilities = cache_capabilities(cache_dir, records, identity)
    else:
        capabilities = ensure_cache(config, request_file, cache_dir, records, identity, needed, run)
    blocked = {}
    for name in experiments:
        needs = VARIANTS[name]
        if needs and not supports(capabilities, "vision" in needs, "waypoint" in needs):
            blocked[name] = "Requested teacher targets incomplete/invalid; see cache.log; not trained with zero KD"
    request["blocked_experiments"] = blocked
    if args.cache_only or (args.require_cache and blocked):
        save(run/"cache_report.json", {"capabilities": capabilities, "blocked_experiments": blocked,
                                      "cache_dir": str(cache_dir), "completed_at": now()})
        if blocked:
            raise RuntimeError("Teacher cache incomplete: " + json.dumps(blocked))
        print("Shared teacher cache complete:", cache_dir, flush=True)
        return
    save(run/"worker_request.json", request)
    completed = run_process([sys.executable, "-u", "-m", "simlingo_base_training.omnidrive_driving_ablations",
                    "--student-worker", str(run/"worker_request.json")], run/"student_library_prefetch.json",
                    prefetch=config.get("prefetch_shared_libraries", True))
    completed.check_returncode()
    print("Completed summary:", run/"summary.json", flush=True)


if __name__ == "__main__":
    main()
