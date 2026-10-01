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
            if token and isinstance(text, str) and text.strip():
                values[token] = " ".join(text.split())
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
    args = parser.parse_args()
    if args.topk < 1:
        parser.error("--topk must be positive")

    records = list(_records(Path(args.manifest)))
    if args.max_samples is not None:
        records = records[: args.max_samples]
    tokenizer = DrivingExplanationTokenizer(args.tokenizer)
    responses = _responses(args.responses) if args.responses else None
    language_root = resolve_data_root(args.language_root) / "desc" / Path(args.manifest).stem
    teacher = OmniDriveTeacher(
        args.omnidrive_repo, args.config, args.checkpoint, device=args.device
    )
    output_root = Path(args.output_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    mode = "on_policy" if responses is not None else "teacher_forcing"
    written = skipped = 0
    for record in tqdm(records, desc=f"cache-language-{mode}"):
        token = record["token"]
        output_path = output_root / token[:2] / f"{token}.pt"
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        if responses is None:
            desc_path = language_root / f"{token}.json"
            if not desc_path.is_file():
                skipped += 1
                continue
            value = json.loads(desc_path.read_text(encoding="utf-8"))
            text = value.get("action", "") if isinstance(value, dict) else ""
        else:
            text = responses.get(token, "")
        if not isinstance(text, str) or not text.strip():
            skipped += 1
            continue
        ids = torch.as_tensor([tokenizer.encode(" ".join(text.split()))], dtype=torch.long)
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
    print(json.dumps({"mode": mode, "written": written, "skipped": skipped}, indent=2))


if __name__ == "__main__":
    main()
