"""Cache OmniDrive sparse token policies for GT or student-rollout responses."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from simlingo_base_training.cache_omnidrive_teacher import _records, _teacher_batch
from simlingo_base_training.nuscenes import LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION
from simlingo_base_training.nuscenes.language import DrivingExplanationTokenizer, resolve_data_root
from simlingo_base_training.nuscenes.teacher import LANGUAGE_QUESTION, OmniDriveTeacher


def _atomic_save(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _responses(path: str) -> dict[str, str]:
    values = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            token = item.get("sample_token", item.get("token"))
            text = item.get("prediction", item.get("text"))
            if token and isinstance(text, str):
                values[token] = {"text": " ".join(text.split()), "token_ids": item.get("token_ids")}
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omnidrive-repo", required=True)
    parser.add_argument("--config", default="projects/configs/OmniDrive/mask_eva_lane_det_vlm.py")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--language-root", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--responses", help="Student JSONL predictions; enables rollout/on-policy mode")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate required cache entries without loading Teacher")
    parser.add_argument("--completion-file", help="Atomically signal successful work before legacy runtime teardown")
    args = parser.parse_args()
    if args.topk < 1:
        parser.error("--topk must be positive")

    records = list(_records(Path(args.manifest)))
    if args.max_samples is not None:
        records = records[: args.max_samples]
    tokenizer = DrivingExplanationTokenizer(args.tokenizer)
    responses = _responses(args.responses) if args.responses else None
    language_root = resolve_data_root(args.language_root) / "desc" / Path(args.manifest).stem
    teacher = None
    output_root = Path(args.output_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    mode = "on_policy" if responses is not None else "teacher_forcing"
    written = skipped = 0
    missing = 0
    for record in tqdm(records, desc=f"cache-language-{mode}"):
        token = record["token"]
        output_path = output_root / token[:2] / f"{token}.pt"
        if responses is None:
            desc_path = language_root / f"{token}.json"
            if not desc_path.is_file():
                skipped += 1
                continue
            value = json.loads(desc_path.read_text(encoding="utf-8"))
            text = value.get("action", "") if isinstance(value, dict) else ""
        else:
            if token not in responses:
                # Records without language annotations are not training examples.
                if not (language_root / f"{token}.json").is_file():
                    skipped += 1
                    continue
                raise ValueError(f"missing student rollout for {token}")
            text = responses[token]["text"]
        exact_ids = responses[token]["token_ids"] if responses is not None else None
        if exact_ids is None and (not isinstance(text, str) or not text.strip()):
            skipped += 1
            continue
        if responses is not None and exact_ids is None:
            raise ValueError("on-policy requires exact token_ids; regenerate student rollouts")
        if exact_ids is not None and (
            len(exact_ids) < 2 or exact_ids[0] != tokenizer.bos_id
            or any(not isinstance(i, int) or i < 0 or i >= tokenizer.vocab_size for i in exact_ids)
        ):
            raise ValueError(f"invalid rollout token_ids for {token}")
        ids = torch.as_tensor([exact_ids if exact_ids is not None else tokenizer.encode(" ".join(text.split()))], dtype=torch.long)
        compatible = False
        if output_path.is_file() and not args.overwrite:
            try:
                cached = torch.load(output_path, map_location="cpu")
                length = ids.size(1) - 1
                compatible = (
                    cached.get("schema_version") == LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION
                    and cached.get("sample_token") == token
                    and cached.get("mode") == mode
                    and cached.get("tokenizer") == str(Path(args.tokenizer).expanduser().resolve())
                    and torch.equal(cached["input_ids"], ids[0, :-1])
                    and tuple(cached["topk_indices"].shape) == (length, args.topk)
                    and tuple(cached["topk_log_probs"].shape) == (length, args.topk)
                    and tuple(cached["other_log_prob"].shape) == (length,)
                    and torch.isfinite(cached["topk_log_probs"]).all().item()
                    and torch.isfinite(cached["other_log_prob"]).all().item()
                )
            except (OSError, RuntimeError, EOFError, KeyError, TypeError, AttributeError):
                compatible = False
        if compatible:
            skipped += 1
            continue
        missing += 1
        if args.check_only:
            continue
        if teacher is None:
            teacher = OmniDriveTeacher(
                args.omnidrive_repo, args.config, args.checkpoint, device=args.device
            )
        score = teacher.score_language(
            _teacher_batch(record, data_root), ids, topk=args.topk, question=LANGUAGE_QUESTION
        )
        entry = {
            "schema_version": LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION,
            "sample_token": token,
            "mode": mode,
            "text": text,
            "tokenizer": str(Path(args.tokenizer).expanduser().resolve()),
            "question": LANGUAGE_QUESTION,
            "input_ids": score["input_ids"][0],
            "topk_indices": score["topk_indices"][0].to(torch.int32),
            "topk_log_probs": score["topk_log_probs"][0].float(),
            "other_log_prob": score["other_log_prob"][0].float(),
        }
        _atomic_save(entry, output_path)
        written += 1
    print(json.dumps({"mode": mode, "written": written, "skipped": skipped, "missing_or_invalid": missing}, indent=2))
    if args.check_only and missing:
        raise SystemExit(2)
    if args.completion_file:
        completion = Path(args.completion_file)
        completion.parent.mkdir(parents=True, exist_ok=True)
        temporary = completion.with_suffix(".tmp")
        temporary.write_text(json.dumps({"mode": mode, "written": written, "skipped": skipped}))
        os.replace(temporary, completion)


if __name__ == "__main__":
    main()
