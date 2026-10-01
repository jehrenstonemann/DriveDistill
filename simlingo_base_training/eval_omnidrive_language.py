"""Evaluate OmniDrive teacher on the student driving-explanation task."""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import torch

from simlingo_base_training.cache_omnidrive_teacher import _records, _teacher_batch
from simlingo_base_training.nuscenes.language import resolve_data_root
from simlingo_base_training.nuscenes.teacher import OmniDriveTeacher


ACTION_QUESTION = "What should be your next action and why?"


def _words(text):
    return text.lower().replace("\n", " ").split()


def _lcs(left, right):
    row = [0] * (len(right) + 1)
    for word in left:
        previous = 0
        for index, other in enumerate(right, 1):
            saved = row[index]
            row[index] = previous + 1 if word == other else max(row[index], row[index - 1])
            previous = saved
    return row[-1]


def _action(text):
    value = text.lower()
    if any(term in value for term in ("remain stationary", "remain stopped", "stay stopped", "stop the")):
        return "stop"
    if "turn left" in value or "left turn" in value:
        return "left"
    if "turn right" in value or "right turn" in value:
        return "right"
    if any(term in value for term in ("proceed straight", "continue straight", "move forward", "proceed forward")):
        return "straight"
    if any(term in value for term in ("proceed", "continue driving", "start moving")):
        return "go"
    return "unknown"


def score(rows):
    rouge, token_f1, action_correct = [], [], 0
    matches, totals = [0] * 4, [0] * 4
    predicted_length = reference_length = 0
    for row in rows:
        prediction, reference = _words(row["prediction"]), _words(row["reference"])
        predicted_length += len(prediction)
        reference_length += len(reference)
        lcs = _lcs(prediction, reference)
        rouge.append(2 * lcs / max(1, len(prediction) + len(reference)))
        overlap = sum((collections.Counter(prediction) & collections.Counter(reference)).values())
        token_f1.append(2 * overlap / max(1, len(prediction) + len(reference)))
        action_correct += _action(row["prediction"]) == _action(row["reference"])
        for n in range(1, 5):
            predicted = collections.Counter(tuple(prediction[i:i+n]) for i in range(len(prediction)-n+1))
            expected = collections.Counter(tuple(reference[i:i+n]) for i in range(len(reference)-n+1))
            matches[n-1] += sum((predicted & expected).values())
            totals[n-1] += sum(predicted.values())
    precisions = [(matches[i] + 1) / (totals[i] + 1) for i in range(4)]
    brevity = 1.0 if predicted_length > reference_length else math.exp(
        1.0 - reference_length / max(1, predicted_length)
    )
    return {
        "samples": len(rows),
        "rouge_l": sum(rouge) / max(1, len(rows)),
        "token_f1": sum(token_f1) / max(1, len(rows)),
        "bleu_4": brevity * math.exp(sum(math.log(value) for value in precisions) / 4),
        "action_accuracy": action_correct / max(1, len(rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omnidrive-repo", required=True)
    parser.add_argument(
        "--config", default="projects/configs/OmniDrive/mask_eva_lane_det_vlm.py"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--language-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    manifest = Path(args.manifest).expanduser().resolve()
    records = list(_records(manifest))
    desc_root = resolve_data_root(args.language_root) / "desc" / manifest.stem
    records = [record for record in records if (desc_root / f"{record['token']}.json").is_file()]
    if args.max_samples:
        records = records[: args.max_samples]

    teacher = OmniDriveTeacher(
        args.omnidrive_repo,
        args.config,
        args.checkpoint,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )

    def action_input_ids(location: str) -> torch.Tensor:
        from projects.mmdet3d_plugin.datasets.utils.constants import DEFAULT_IMAGE_TOKEN
        from projects.mmdet3d_plugin.datasets.utils.data_utils import preprocess

        city = location.split("-")[0]
        sources = [[
            {
                "from": "human",
                "value": DEFAULT_IMAGE_TOKEN + "\n" + f"You are driving in {city}. " + ACTION_QUESTION,
            },
            {"from": "gpt", "value": ""},
        ]]
        input_ids = preprocess(sources, teacher.model.tokenizer, True, False)["input_ids"]
        if isinstance(input_ids, list):
            input_ids = input_ids[0].unsqueeze(0)
        elif input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        return input_ids.to(teacher.device)

    teacher._planning_input_ids = action_input_ids
    rows = []
    with torch.inference_mode():
        for index, record in enumerate(records, 1):
            result = teacher(_teacher_batch(record, Path(args.data_root)), generate_planning=True)
            reference = json.loads(
                (desc_root / f"{record['token']}.json").read_text(encoding="utf-8")
            )["action"]
            rows.append({
                "sample_token": record["token"],
                "prediction": result["planning_text"].strip(),
                "reference": " ".join(reference.split()),
            })
            if index % 100 == 0 or index == len(records):
                print(f"generated {index}/{len(records)}", flush=True)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    metrics = score(rows)
    metrics["question"] = ACTION_QUESTION
    metrics["max_new_tokens"] = args.max_new_tokens
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
