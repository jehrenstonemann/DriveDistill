"""Native teacher cache with batched perception and vision-free plan generation.

Carriers/state retain their native precision. FP16 KD targets alone are NOT
sufficient to reconstruct the original planning context without quantization.
"""
import argparse
import json
from pathlib import Path
from stat import S_ISREG
import time

import torch

from simlingo_base_training.cache_omnidrive_teacher import (
    _atomic_save, _load, _scene_groups, _teacher_batch, _teacher_batch_many,
)
from simlingo_base_training.nuscenes.geometry import parse_planning_trajectory
from simlingo_base_training.nuscenes.teacher import OmniDriveTeacher, _seeded_torch_rng
from simlingo_base_training.omnidrive_driving_ablations import rows, save, weights, cache_ready
from simlingo_base_training.planning_recovery import recover_plan


def valid_features(value, vision):
    if not isinstance(value, dict) or value.get("carrier_precision") != "native_unquantized":
        return False
    shapes = {"object_carrier": (256, 256), "map_carrier": (256, 256), "state_token": (1, 4096)}
    if vision:
        shapes["teacher_visual"] = (6, 36, 1024)
    return all(torch.is_tensor(value.get(key)) and tuple(value[key].shape) == shape
               and bool(torch.isfinite(value[key]).all()) for key, shape in shapes.items())


def context_from_entry(teacher, value):
    """Exactly the native object projection + state + map projection ordering."""
    objects = teacher.object_head.output_projection
    maps = teacher.map_head.output_projection
    obj = objects(value["object_carrier"].to(device=teacher.device, dtype=objects.weight.dtype)[None])
    lane = maps(value["map_carrier"].to(device=teacher.device, dtype=maps.weight.dtype)[None])
    state = value["state_token"].to(device=teacher.device, dtype=obj.dtype)[None]
    result = torch.cat([obj, state, lane], dim=1)
    # Native projection hooks would otherwise retain every scoring input.
    for values in teacher._captures.values():
        values.clear()
    if tuple(result.shape) != (1, 513, 4096):
        raise ValueError("Unexpected reconstructed planning context")
    return result


def generate_plan(teacher, context, record, attempt=0):
    question = "Please provide the planning trajectory for the ego car without reasons. Return exactly six (x, y) coordinate pairs in the format [PT, (x1, y1), (x2, y2), (x3, y3), (x4, y4), (x5, y5), (x6, y6)]. Do not omit any point or comma."
    if attempt >= 3:
        question = ("Predict the ego car's future trajectory at all SIX future times: "
                    "0.5, 1.0, 1.5, 2.0, 2.5 and 3.0 seconds. "
                    "Return six distinct coordinate entries, one per time, even if the car stops. "
                    "Use exactly [PT, (x1, y1), (x2, y2), (x3, y3), (x4, y4), (x5, y5), (x6, y6)]. "
                    "Include the sixth coordinate pair and all commas. No reasons or code.")
    inputs = (teacher._planning_input_ids(record["location"]) if attempt == 0 else
              teacher._prompt_input_ids(record["location"], question))
    seed = (teacher._sample_seed(record["token"]) + 104729 * attempt) % (2**31)
    with _seeded_torch_rng(seed, teacher.device):
        options = {"do_sample": attempt >= 2}
        if attempt >= 2:
            options.update(temperature=min(0.2 + max(0, attempt-2) * 0.1, 0.8), top_p=0.9)
        output = teacher.model.lm_head.generate(inputs=inputs, images=context, **options,
            num_beams=1, max_new_tokens=teacher.max_new_tokens, use_cache=True)
    text = teacher.model.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
    trajectory, mask = parse_planning_trajectory(text, 6, True)
    return {"teacher_trajectory": torch.from_numpy(trajectory.copy()),
            "teacher_trajectory_mask": torch.from_numpy(mask.copy()), "planning_text": text,
            "generation": {"enabled": True, **teacher.generation_identity, "sample_seed": seed,
                           **options, "recovery_attempt": attempt, "question": question if attempt else "native"}}


def unquantized(teacher, output, index):
    result = dict(output)
    result["object_carrier"] = teacher._captures["object"][0][index].detach().cpu()
    result["map_carrier"] = teacher._captures["map"][0][index].detach().cpu()
    result["state_token"] = teacher._captures["state"][0][index].reshape(1, 4096).detach().cpu()
    result["carrier_precision"] = "native_unquantized"
    return result


def seal(path, value):
    stat = path.stat()
    mask = value.get("teacher_trajectory_mask")
    trajectory = value.get("teacher_trajectory")
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sample_token": value.get("sample_token"),
        "features_valid": valid_features(value, False), "vision_valid": valid_features(value, True),
        "plan_valid": bool(torch.is_tensor(mask) and tuple(mask.shape) == (6,) and mask.all()
                           and torch.is_tensor(trajectory) and tuple(trajectory.shape) == (6, 2)
                           and torch.isfinite(trajectory).all())}


def sealed_unchanged(path, entry, token):
    """Only skip tensor decoding for an already validated, unchanged payload."""
    if not entry or entry.get("sample_token") != token or not entry.get("features_valid"):
        return False
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    return (S_ISREG(stat.st_mode) and
            (entry.get("size"), entry.get("mtime_ns")) == (stat.st_size, stat.st_mtime_ns))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text())
    config = request["config"]
    needed = {k for name in request["experiments"] for k, v in weights(name, config).items() if k != "gt" and v > 0}
    vision, planning = "vision" in needed, "waypoint" in needed
    records = [r for r in rows(Path(request["manifest_dir"])/"train.jsonl") if all(r["future_mask"])]
    if not records:
        raise ValueError("No training frames")
    root = Path(request["cache_dir"])
    root.mkdir(parents=True, exist_ok=True)
    index_file = root/"index.json"
    previous = json.loads(index_file.read_text()) if index_file.exists() else {}
    if previous and previous["identity"] != request["identity"]:
        raise ValueError("Cache identity mismatch")
    entries = previous.get("entries", {})
    def path_for(record):
        return root/record["token"][:2]/(record["token"]+".pt")
    def update(record, value):
        path = path_for(record)
        _atomic_save(value, path)
        entries[record["token"]] = seal(path, value)
    def write_index():
        save(index_file, {"identity": request["identity"], "entries": entries})
    started = time.perf_counter()
    teacher = OmniDriveTeacher(config["teacher_repo"], config["teacher_config"],
        config["teacher_checkpoint"], cache_vision=vision, do_sample=False)
    torch.cuda.synchronize()
    timings = {"model_load_seconds": time.perf_counter()-started}
    actual_seeds = teacher.carrier_seeds()
    expected_seeds = torch.load(config["teacher_seed_path"], map_location="cpu")
    for key in ("object_query_seed", "map_query_seed"):
        if not torch.equal(actual_seeds[key], expected_seeds[key]):
            raise ValueError("Teacher query seeds differ from the common baseline: "+key)
    _atomic_save(actual_seeds, root/"teacher_carrier_seeds.pt")

    # Numerical equivalence and valid planning are checked BEFORE a full cache.
    projected = {"object": [], "map": []}
    hooks = [teacher.object_head.output_projection.register_forward_hook(
                 lambda _m, _i, out: projected["object"].append(out.detach())),
             teacher.map_head.output_projection.register_forward_hook(
                 lambda _m, _i, out: projected["map"].append(out.detach()))]
    output = teacher(_teacher_batch(records[0], Path(request["data_root"])), generate_planning=False)
    first = unquantized(teacher, output, 0)
    reference = torch.cat([projected["object"][0], teacher._captures["state"][0].reshape(1, 1, 4096),
                           projected["map"][0]], dim=1)
    for hook in hooks:
        hook.remove()
    rebuilt = context_from_entry(teacher, first)
    error = float((reference-rebuilt).abs().max())
    if not torch.allclose(reference, rebuilt, atol=1e-6, rtol=1e-6):
        raise ValueError("Cached carrier planning context differs: max error=%g" % error)
    probe = {"max_abs_context_error": error, "source_precision": str(first["object_carrier"].dtype)}
    if planning:
        original = generate_plan(teacher, reference, records[0])
        reconstructed = generate_plan(teacher, rebuilt, records[0])
        if original["planning_text"] != reconstructed["planning_text"]:
            raise ValueError("Reconstructed context changed greedy teacher generation")
        probe.update(planning_text=original["planning_text"], plan_valid=bool(original["teacher_trajectory_mask"].all()))
        save(root/"context_probe.json", probe)
        if not probe["plan_valid"]:
            # Still finish useful batched features with this already-loaded
            # teacher. Parent explicitly BLOCKS trajectory cases, never zero-KD.
            probe["planning_error"] = "Native teacher did not generate six valid points"
            save(root/"context_probe.json", probe)
            print(probe["planning_error"], flush=True)
    else:
        save(root/"context_probe.json", probe)
    del reference, rebuilt

    started = time.perf_counter()
    computed = reused = 0
    groups = ([] if cache_ready(root, records, request["identity"], vision, False)
              else _scene_groups(records, int(config["teacher_batch_size"])))
    for group in groups:
        # Replaying incomplete scene groups preserves native temporal memory;
        # completed groups need no vision/model forward at all.
        cached = {r["token"]: _load(path_for(r)) for scene in group for r in scene}
        if all(valid_features(value, vision) for value in cached.values()):
            reused += len(cached)
            continue
        teacher.reset_memory()
        teacher.current_scene_token = None
        for frame in range(max(map(len, group))):
            active = [frame < len(scene) for scene in group]
            batch_records = [scene[frame] if flag else scene[-1] for scene, flag in zip(group, active)]
            outputs = teacher.forward_batch_no_planning(_teacher_batch_many(batch_records, Path(request["data_root"])))
            for slot, (record, value, flag) in enumerate(zip(batch_records, outputs, active)):
                if not flag:
                    continue
                old = cached[record["token"]]
                if valid_features(old, vision):
                    reused += 1
                    continue
                fresh = unquantized(teacher, value, slot)
                if not valid_features(fresh, vision):
                    raise ValueError("Invalid native perception target: "+record["token"])
                if valid_features(old, False) and all(torch.equal(old[k], fresh[k]) for k in ("object_carrier", "map_carrier", "state_token")):
                    for key in ("teacher_trajectory", "teacher_trajectory_mask", "planning_text", "generation"):
                        fresh[key] = old[key]
                update(record, fresh)
                computed += 1
    # Include reused payloads in the seal even after an interrupted index write.
    for record in records:
        path = path_for(record)
        entry = entries.get(record["token"], {})
        stat = path.stat()
        if (entry.get("size"), entry.get("mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
            entries[record["token"]] = seal(path, _load(path))
    write_index()
    torch.cuda.synchronize()
    timings.update(perception_seconds=time.perf_counter()-started, perception_computed=computed, perception_reused=reused)

    started = time.perf_counter()
    generated = 0
    failures = {}
    if planning:
        for record in records:
            path = path_for(record)
            entry = entries.get(record["token"], {})
            if entry.get("plan_valid") and sealed_unchanged(path, entry, record["token"]):
                continue
            value = _load(path)
            if seal(path_for(record), value)["plan_valid"]:
                continue
            context = context_from_entry(teacher, value)
            result, history = recover_plan(
                lambda attempt: generate_plan(teacher, context, record, attempt),
                lambda result: bool(result["teacher_trajectory_mask"].all()),
                initial=value if value.get("planning_text") else None, attempts=12,
                clear_oom=torch.cuda.empty_cache)
            if result is not None:
                value.update(result)
            if value.get("planning_attempts"):
                value.setdefault("planning_prior_attempts", []).append(value["planning_attempts"])
            value["planning_attempts"] = history
            update(record, value)
            generated += 1
            if generated == 1 or len(history) > 1:
                write_index()
                print("Planning recovery result:", record["token"], "valid=", entries[record["token"]]["plan_valid"],
                      "attempts=", json.dumps(history), flush=True)
            if not entries[record["token"]]["plan_valid"]:
                failures[record["token"]] = history
                save(root/"planning_failures.json", failures)
                print("Invalid teacher plan after bounded retries; continuing:", record["token"], flush=True)
            if generated % 100 == 0:
                write_index()
                print("Generated plans:", generated, flush=True)
    write_index()
    torch.cuda.synchronize()
    timings.update(planning_seconds=time.perf_counter()-started, plans_generated=generated,
                   samples=len(records), peak_vram_bytes=torch.cuda.max_memory_allocated())
    save(root/"timing.json", timings)
    save(root/"planning_report.json", {"samples": len(records), "valid": sum(bool(v.get("plan_valid")) for v in entries.values()),
                                      "failed": len(failures), "failures": failures, "completed_scan": True})
    print(json.dumps(timings), flush=True)
    if failures:
        raise RuntimeError("Planning scan completed, %d frames still invalid; see planning_report.json" % len(failures))


if __name__ == "__main__":
    main()
