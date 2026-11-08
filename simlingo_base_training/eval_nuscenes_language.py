"""Generate and score nuScenes student driving explanations."""

import argparse
import collections
import json
import math
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from simlingo_base_training.nuscenes.language import DrivingExplanationTokenizer
from simlingo_base_training.predict_nuscenes import _move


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
    rouge, f1, action_correct = [], [], 0
    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    predicted_length = reference_length = 0
    for row in rows:
        prediction, reference = _words(row["prediction"]), _words(row["reference"])
        predicted_length += len(prediction)
        reference_length += len(reference)
        lcs = _lcs(prediction, reference)
        rouge.append(2 * lcs / max(1, len(prediction) + len(reference)))
        prediction_counts, reference_counts = collections.Counter(prediction), collections.Counter(reference)
        overlap = sum((prediction_counts & reference_counts).values())
        f1.append(2 * overlap / max(1, len(prediction) + len(reference)))
        action_correct += _action(row["prediction"]) == _action(row["reference"])
        for n in range(1, 5):
            pred_ngrams = collections.Counter(tuple(prediction[i:i+n]) for i in range(len(prediction)-n+1))
            ref_ngrams = collections.Counter(tuple(reference[i:i+n]) for i in range(len(reference)-n+1))
            matches[n-1] += sum((pred_ngrams & ref_ngrams).values())
            totals[n-1] += sum(pred_ngrams.values())
    precisions = [(matches[i] + 1) / (totals[i] + 1) for i in range(4)]
    brevity = 1.0 if predicted_length > reference_length else math.exp(
        1.0 - reference_length / max(1, predicted_length)
    )
    return {
        "samples": len(rows),
        "rouge_l": sum(rouge) / max(1, len(rouge)),
        "token_f1": sum(f1) / max(1, len(f1)),
        "bleu_4": brevity * math.exp(sum(math.log(value) for value in precisions) / 4),
        "action_accuracy": action_correct / max(1, len(rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--rollout-only", action="store_true")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.model.stage1_ckpt = args.checkpoint
    cfg.model.teacher_seed_path = ""
    cfg.model.allow_random_seeds = True
    cfg.data_module.predict_split = args.split
    cfg.data_module.language_teacher_cache_dir = None
    cfg.data_module.language_teacher_cache_required = False
    if args.max_samples:
        cfg.data_module.max_samples = args.max_samples
    model = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    tokenizer = DrivingExplanationTokenizer(
        cfg.data_module.language_tokenizer_path, cfg.data_module.language_max_length
    )
    data_module = hydra.utils.instantiate(cfg.data_module)
    data_module.setup("predict")
    rows = []
    with torch.inference_mode():
        for batch in data_module.predict_dataloader():
            tokens = batch["metadata"]["sample_token"]
            references = batch["metadata"]["language_text"]
            moved = _move(batch["student"], device)
            trajectory, generated = model.student.generate_explanation(
                moved, tokenizer.bos_id, tokenizer.eos_id,
                cfg.data_module.language_max_length - 1,
            )
            for token, points, ids, reference in zip(
                tokens, trajectory["trajectory"].cpu(), generated.cpu(), references
            ):
                rows.append({
                    "sample_token": token,
                    "trajectory": points.float().tolist(),
                    "prediction": tokenizer.decode(ids.tolist()),
                    "token_ids": rollout_token_ids(ids.tolist(), tokenizer.bos_id, tokenizer.eos_id),
                    "reference": reference,
                })
                if args.max_samples and len(rows) >= args.max_samples:
                    break
            if args.max_samples and len(rows) >= args.max_samples:
                break
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if args.rollout_only:
        print(f"wrote {len(rows)} student rollouts to {output}")
        return
    metrics = score(rows)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def rollout_token_ids(ids, bos_id, eos_id):
    """Preserve exact generated prefixes, trimming batch EOS padding."""
    values = [int(i) for i in ids]
    if eos_id in values:
        values = values[:values.index(eos_id) + 1]
    return [int(bos_id), *values]


if __name__ == "__main__":
    main()
