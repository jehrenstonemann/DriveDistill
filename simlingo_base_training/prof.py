"""Profile token generation speed — x-small-qwen model, KV cache, Flash Attention."""
import sys
from pathlib import Path
_repo = Path(__file__).resolve().parent.parent
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

import time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

# Force CUDA Flash Attention backend
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_math_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)


def build_xsmall_model(device="cuda"):
    from transformers import LlamaConfig, LlamaModel, AutoTokenizer
    from simlingo_base_training.models.language_model.llama import CONFIGS

    config_overrides = CONFIGS["x-small-qwen"].copy()
    config_overrides["_attn_implementation"] = "sdpa"
    configuration = LlamaConfig(**config_overrides)
    inner = LlamaModel(configuration)

    class _Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = inner
            self.hidden_size = inner.config.hidden_size
            self.tokenizer = AutoTokenizer.from_pretrained(
                "OpenGVLab/InternVL2-1B", trust_remote_code=True
            )
            if self.tokenizer.bos_token is None:
                self.tokenizer.bos_token = '<|im_start|>'
                self.tokenizer.bos_token_id = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.vocab_size = inner.config.vocab_size
            self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
            self.lm_head.weight = inner.embed_tokens.weight

        @property
        def dtype(self):
            return next(self.model.parameters()).dtype

    model = _Wrapper().to(device).to(dtype=torch.float16)
    model.eval()
    return model


@torch.no_grad()
def generate(model, input_embeds, max_new_tokens=20, use_cache=True, eos_token_id=None):
    B = input_embeds.size(0)
    embed_w = model.model.embed_tokens.weight
    lm_head_w = model.lm_head.weight

    out = model.model(inputs_embeds=input_embeds, use_cache=use_cache)
    past = out.past_key_values if use_cache else None
    last = out.last_hidden_state[:, -1:]

    sampled = torch.empty((B, max_new_tokens), device=input_embeds.device, dtype=torch.long)
    if eos_token_id is not None:
        sampled.fill_(eos_token_id)
    incomplete = torch.ones(B, dtype=torch.bool, device=input_embeds.device)
    times = []

    for i in range(max_new_tokens):
        t0 = time.perf_counter()
        logits = F.linear(last, lm_head_w)
        nxt = logits[:, -1].argmax(dim=-1)
        nxt_emb = F.embedding(nxt.unsqueeze(1), embed_w)

        if use_cache:
            out = model.model(inputs_embeds=nxt_emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
        else:
            input_embeds = torch.cat([input_embeds, nxt_emb], dim=1)
            out = model.model(inputs_embeds=input_embeds)

        last = out.last_hidden_state[:, -1:]
        dt = time.perf_counter() - t0
        times.append(dt)
        sampled[incomplete, i] = nxt[incomplete]
        if eos_token_id is not None:
            incomplete = sampled[:, i] != eos_token_id
            if not incomplete.any():
                sampled = sampled[:, :i + 1]
                break

    return sampled, times


def main():
    device = "cuda"
    print(f"Device: {device}")

    model = build_xsmall_model(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {total_params:.1f}M params, fp16")

    B, prefix_len = 1, 80
    bos_id = model.tokenizer.bos_token_id or 0
    eos_id = model.tokenizer.eos_token_id

    prefix = torch.randn(B, prefix_len, model.hidden_size, device=device, dtype=torch.float16)
    bos = model.model.embed_tokens(torch.tensor([[bos_id]] * B, device=device))
    inp = torch.cat([prefix, bos], dim=1)

    print("Warmup...")
    for _ in range(5):
        generate(model, inp, max_new_tokens=5, use_cache=True, eos_token_id=eos_id)
    torch.cuda.synchronize()

    n_tokens = 20

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, times_kv = generate(model, inp, max_new_tokens=n_tokens, use_cache=True, eos_token_id=eos_id)
    torch.cuda.synchronize()
    dt_kv = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, times_nc = generate(model, inp, max_new_tokens=n_tokens, use_cache=False, eos_token_id=eos_id)
    torch.cuda.synchronize()
    dt_nc = time.perf_counter() - t0

    print(f"\n{'='*60}")
    print(f"KV Cache + Flash:  total={dt_kv:.3f}s  "
          f"avg={np.mean(times_kv)*1000:.1f}ms/tok  "
          f"min={np.min(times_kv)*1000:.1f}ms  max={np.max(times_kv)*1000:.1f}ms")
    print(f"No Cache + Flash:  total={dt_nc:.3f}s  "
          f"avg={np.mean(times_nc)*1000:.1f}ms/tok  "
          f"min={np.min(times_nc)*1000:.1f}ms  max={np.max(times_nc)*1000:.1f}ms")
    print(f"Speedup:           {dt_nc/dt_kv:.1f}x")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
