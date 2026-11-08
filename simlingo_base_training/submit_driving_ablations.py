"""Submit isolated, configuration-snapshotted driving ablations (no torch imports)."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

from .omnidrive_driving_ablations import ROOT, VARIANTS, ledger, save, validate_config, resolve_cache, cache_capabilities, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "ablation_configs/omnidrive_driving.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reuse-cache-from", help="Explicitly reuse the audited failed run's sealed targets")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                        help="Submit only these cases; default: all six")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.reuse_cache_from:
        config["reuse_cache_from"] = str(Path(args.reuse_cache_from).resolve())
    validate_config(config, False)
    manifest = Path(config["manifest_dir"])/"train.jsonl"
    root, identity = resolve_cache(config, manifest, reuse=not args.dry_run)
    capabilities = cache_capabilities(root, rows(manifest), identity)
    if args.dry_run and config.get("reuse_cache_from"):
        source = Path(config["reuse_cache_from"])
        old = json.loads((source/"index.json").read_text())["identity"]
        if {k:v for k,v in old.items() if k != "worker_sha256"} != {k:v for k,v in identity.items() if k != "worker_sha256"}:
            raise ValueError("Source cache identity mismatch")
        capabilities = cache_capabilities(source, rows(manifest), old)
    features_ready = capabilities["features"] and capabilities["vision"]
    config["expected_cache_identity"] = identity
    selected = list(dict.fromkeys(args.variants)) if args.variants else list(VARIANTS)
    needs_planning = any(name in ("gt_teacher_trajectory", "gt_all") for name in selected)
    stages = ([] if features_ready else ["cache_features"]) + (["cache_planning"] if needs_planning else []) + selected
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    suite = Path(config["output_root"]) / ("formal_" + stamp)
    snapshot = suite / "config.json"
    jobs = []
    common = ["sbatch", "--parsable", "--chdir=" + str(ROOT)]
    report = {"suite": str(suite), "configuration": config, "jobs": jobs,
              "resources_per_job": "1 A40, 16 CPUs, 64GB RAM, 48h wall limit",
              "estimate_hours_excluding_queue": {"cache": [30, 36], "each_train_eval": [30, 36]},
              "estimate_caveat": "GPU B8 repeated-two-frame benchmark excludes loader; cache planning extrapolated from two frames"}
    audit_root = Path(config["reuse_cache_from"]) if config.get("reuse_cache_from") else root
    index_path = audit_root/"index.json"
    if features_ready and index_path.is_file():
        entries = json.loads(index_path.read_text()).get("entries", {})
        missing = sum(not entries.get(record["token"], {}).get("plan_valid", False)
                      for record in rows(manifest) if all(record["future_mask"]))
        report["missing_plans_at_submit"] = missing
        if missing <= 1:
            report["estimate_hours_excluding_queue"] = {"cache": [1/6, 0.5], "each_train_eval": [22, 24]}
            report["estimate_caveat"] = "Single-frame bounded recovery plus teacher initialization/audit; training range from four completed 30-epoch full-data ablations, not guaranteed wall time"
    report["selected_variants"] = selected
    report.update(cache_dir=str(root), cache_capabilities_at_submit=capabilities)
    if not args.dry_run:
        suite.mkdir(parents=True, exist_ok=False)
        (suite / "slurm").mkdir()
        save(snapshot, config)
        save(suite / "submission.json", report)
        ledger("REGISTER selected driving ablations " + ",".join(selected) + "; " + json.dumps(report))
    cache_ids = {}
    for variant in stages:
        dependency = None
        if variant in ("gt_teacher_trajectory", "gt_all"):
            dependency = cache_ids["cache_planning"]
        elif variant not in ("gt", "cache_features") and not features_ready:
            dependency = cache_ids["cache_features"]
        command = common + ["--job-name=omni_abl_" + variant,
            "--output=" + str(suite / "slurm" / (variant + "_%j.out")),
            "--error=" + str(suite / "slurm" / (variant + "_%j.err"))]
        if variant == "cache_planning" and report.get("missing_plans_at_submit") in (0, 1):
            # A one-frame recovery must not ask the scheduler for 48 hours.
            command += ["--time=00:45:00"]
            report["cache_recovery_wall_limit_minutes"] = 45
        if dependency:
            command += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
        command += [str(ROOT / "slurm_omnidrive_driving_ablation.sh"), str(snapshot),
                    str(suite / variant), variant]
        if args.dry_run:
            job_id = variant.upper()+"_JOB_ID"
        else:
            try:
                job_id = subprocess.check_output(command, text=True).strip().split(";")[0]
                if not job_id.isdigit():
                    raise RuntimeError("Unexpected sbatch job ID: " + job_id)
            except Exception as exc:
                report["submission_error"] = str(exc)
                save(suite / "submission.json", report)
                ledger("SUBMISSION FAILED (already submitted jobs retained): " + json.dumps(report))
                raise
        if variant.startswith("cache_"):
            cache_ids[variant] = job_id
        jobs.append({"variant": variant, "job_id": job_id, "command": command,
                     "dependency": "afterok:" + dependency if dependency else None})
        if not args.dry_run:
            save(suite / "submission.json", report)
            ledger("SUBMITTED " + json.dumps(jobs[-1]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
