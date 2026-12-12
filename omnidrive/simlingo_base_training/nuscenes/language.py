"""Tokenizer utilities for the nuScenes driving-explanation student."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Iterable, List

import sentencepiece as spm


def resolve_data_root(root: str) -> Path:
    path = Path(root).expanduser().resolve()
    nested = path / "data_nusc"
    return nested if nested.is_dir() else path


def iter_actions(data_root: str, split: str = "train") -> Iterable[str]:
    root = resolve_data_root(data_root) / "desc" / split
    if not root.is_dir():
        raise FileNotFoundError(f"missing OmniDrive descriptions: {root}")
    for path in sorted(root.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        action = value.get("action", "") if isinstance(value, dict) else ""
        if isinstance(action, str) and action.strip():
            yield " ".join(action.split())


def train_tokenizer(data_root: str, output_dir: str, vocab_size: int = 8000) -> Path:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "student_action.model"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as corpus:
        count = 0
        for action in iter_actions(data_root):
            corpus.write(action + "\n")
            count += 1
        corpus.flush()
        if count == 0:
            raise ValueError("no action text found for tokenizer training")
        spm.SentencePieceTrainer.train(
            input=corpus.name,
            model_prefix=str(output / "student_action"),
            vocab_size=int(vocab_size),
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3,
            hard_vocab_limit=True,
        )
    return model_path


class DrivingExplanationTokenizer:
    def __init__(self, path: str, max_length: int = 192):
        model_path = Path(path).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"missing student tokenizer: {model_path}")
        self.max_length = int(max_length)
        self.processor = None
        self.tokenizer = None
        if model_path.is_dir():
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), use_fast=False, local_files_only=True
            )
            # OmniDrive uses the LLaMA unknown token for right padding.
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
            self.tokenizer.padding_side = "right"
            self.pad_id = int(self.tokenizer.pad_token_id)
            self.bos_id = int(self.tokenizer.bos_token_id)
            self.eos_id = int(self.tokenizer.eos_token_id)
        else:
            self.processor = spm.SentencePieceProcessor(model_file=str(model_path))
            self.pad_id = int(self.processor.pad_id())
            self.bos_id = int(self.processor.bos_id())
            self.eos_id = int(self.processor.eos_id())

    @property
    def vocab_size(self) -> int:
        if self.tokenizer is not None:
            return int(len(self.tokenizer))
        return int(self.processor.vocab_size())

    def encode(self, text: str) -> List[int]:
        if self.tokenizer is not None:
            content = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            content = self.processor.encode(text, out_type=int)
        content = content[: self.max_length - 2]
        return [self.bos_id, *content, self.eos_id]

    def decode(self, ids: Iterable[int]) -> str:
        ignored = {self.pad_id, self.bos_id, self.eos_id}
        values = [int(i) for i in ids if int(i) not in ignored]
        if self.tokenizer is not None:
            return self.tokenizer.decode(values, skip_special_tokens=True).strip()
        return self.processor.decode(values).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args()
    path = train_tokenizer(args.data_root, args.output_dir, args.vocab_size)
    print(path)


if __name__ == "__main__":
    main()
