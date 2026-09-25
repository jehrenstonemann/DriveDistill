"""Inference runtime for a frozen RT-VLA driver plus Stage-2 commentary model."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from simlingo_base_training.models.language_model import llama as llama_module
from simlingo_base_training.models.language_model.llama import Llama
from simlingo_base_training.models.perceiver import PerceiverResampler
from simlingo_base_training.utils.custom_types import DrivingInput


LANGUAGE_PREFIXES = ("lang_llm.", "vis_proj_to_lang.", "adp_proj_to_lang.", "perceiver.")


def _normalize_key(key: str) -> str:
    for prefix in ("module.", "_forward_module."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _read_checkpoint_state(checkpoint: Path) -> Dict[str, Tensor]:
    checkpoint = checkpoint.expanduser().resolve()
    if checkpoint.is_file():
        raw = torch.load(checkpoint, map_location="cpu")
    else:
        candidates = (
            checkpoint / "pytorch_model.pt",
            checkpoint / "checkpoint" / "mp_rank_00_model_states.pt",
            checkpoint / "mp_rank_00_model_states.pt",
        )
        model_file = next((path for path in candidates if path.is_file()), None)
        if model_file is None:
            raise FileNotFoundError(
                f"No consolidated or DeepSpeed model state found under {checkpoint}"
            )
        raw = torch.load(model_file, map_location="cpu")
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)!r}")
    state = raw.get("module", raw.get("state_dict", raw))
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a model state dictionary")
    return {_normalize_key(key): value for key, value in state.items()}


class LanguageRuntime(nn.Module):
    """Language-only weights from Stage 2, independent of the driving checkpoint."""

    def __init__(self, attention_implementation: str = "sdpa") -> None:
        super().__init__()
        if attention_implementation not in {"eager", "sdpa"}:
            raise ValueError("attention_implementation must be 'eager' or 'sdpa'")
        if attention_implementation == "sdpa":
            llama_module.CONFIGS["x-small-qwen"] = {
                **llama_module.CONFIGS["x-small-qwen"],
                "_attn_implementation": "sdpa",
            }
        self.lang_llm = Llama(variant="x-small-qwen", lora=False)
        self.vis_proj_to_lang = nn.Linear(512, 1024, bias=False)
        self.adp_proj_to_lang = nn.Linear(512, 1024, bias=False)
        self.perceiver = PerceiverResampler(dim=512, num_queries=64, num_layers=2)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        device: torch.device,
        attention_implementation: str = "sdpa",
    ) -> "LanguageRuntime":
        state = _read_checkpoint_state(Path(checkpoint))
        language_state = {
            key: value for key, value in state.items() if key.startswith(LANGUAGE_PREFIXES)
        }
        if not language_state:
            raise RuntimeError("Checkpoint contains no Stage-2 language weights")

        runtime = cls(attention_implementation=attention_implementation)
        missing, unexpected = runtime.load_state_dict(language_state, strict=False)
        allowed_missing = {"lang_llm.lm_head.weight"}
        bad_missing = [key for key in missing if key not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Language checkpoint mismatch: missing={bad_missing[:10]}, "
                f"unexpected={unexpected[:10]}"
            )
        return runtime.to(device=device, dtype=torch.float16).eval()

    @torch.inference_mode()
    def generate(
        self,
        fixed_embeds: Tensor,
        adaptor_features: Tensor,
        max_new_tokens: int = 20,
        force_max_tokens: bool = False,
    ) -> Tensor:
        vis_prefix = self.vis_proj_to_lang(fixed_embeds.to(torch.float16))
        adaptor_prefix = self.adp_proj_to_lang(adaptor_features.to(torch.float16))
        bos_id = self.lang_llm.tokenizer.bos_token_id
        bos = self.lang_llm.model.embed_tokens(
            torch.tensor([[bos_id]], device=vis_prefix.device)
        ).expand(vis_prefix.size(0), 1, -1)
        prefix = torch.cat([vis_prefix, adaptor_prefix, bos], dim=1)
        sampled, _ = self.lang_llm.greedy_sample(
            prefix,
            eos_token_id=(
                None if force_max_tokens else self.lang_llm.tokenizer.eos_token_id
            ),
            max_new_tokens=max_new_tokens,
        )
        return sampled

    def decode(self, sampled: Tensor) -> list[str]:
        return self.lang_llm.tokenizer.batch_decode(sampled, skip_special_tokens=True)


@torch.inference_mode()
def driving_and_language_forward(
    student: nn.Module,
    language: LanguageRuntime,
    driving_input: DrivingInput,
    max_new_tokens: int = 20,
    force_max_tokens: bool = False,
) -> Tuple[Tensor | None, Tensor | None, Tensor]:
    """Run commentary without changing the validated uncompressed driving path."""
    raw_vision, _ = student.vision_model.forward(
        driving_input.camera_images, image_sizes=driving_input.image_sizes
    )
    student_vision = student.language_projection(raw_vision)
    adaptor_inputs = student.adaptors(driving_input)["inputs"]

    driving_features = student.forward_model(
        driving_input, adaptor_inputs, vis_emb=student_vision
    )
    predictions = student.adaptors.driving.get_predictions(driving_features)

    compressed_vision = language.perceiver(student_vision.to(torch.float16))
    fixed_embeds, _ = student.get_fixed_input_embeds(
        driving_input, vision_embeds=compressed_vision
    )
    language_features = student.forward_model(
        driving_input, adaptor_inputs, vis_emb=compressed_vision
    )
    generate_kwargs = {}
    if force_max_tokens:
        generate_kwargs["force_max_tokens"] = True
    sampled = language.generate(
        fixed_embeds,
        language_features,
        max_new_tokens,
        **generate_kwargs,
    )
    return predictions.get("speed_wps"), predictions.get("route"), sampled
