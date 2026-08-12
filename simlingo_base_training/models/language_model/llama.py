import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, LlamaModel
from typing import Any, Dict, Optional, Tuple


CONFIGS: Dict[str, Dict[str, Any]] = {
    "debug": dict(num_hidden_layers=2, num_attention_heads=2, hidden_size=32, intermediate_size=64),
    "legacy-tiny": dict(num_hidden_layers=8, num_attention_heads=16, hidden_size=2048, intermediate_size=4096),
    # -- auto-regressive driving models --
    "tiny": dict(num_hidden_layers=12, num_attention_heads=8, hidden_size=512, intermediate_size=2048),  # 50M
    "x-small": dict(num_hidden_layers=14, num_attention_heads=8, hidden_size=1024, intermediate_size=4096),  # 235M
    "small": dict(num_hidden_layers=22, num_attention_heads=8, hidden_size=1024, intermediate_size=4096),  # 369M
    "medium": dict(num_hidden_layers=22, num_attention_heads=12, hidden_size=1536, intermediate_size=4096),  # 623M
    "large": dict(num_hidden_layers=22, num_attention_heads=16, hidden_size=2048, intermediate_size=5632),  # 1.1B
    # -- gaia world models --
    "gaia-large": dict(num_hidden_layers=22, num_attention_heads=16, hidden_size=1536, intermediate_size=4096),  # 623M
    # -- language models --
    "7B": dict(num_hidden_layers=32, num_attention_heads=32, hidden_size=4096, intermediate_size=11008),  # 6476M
    "13B": dict(num_hidden_layers=40, num_attention_heads=40, hidden_size=5120, intermediate_size=11008),
    "70B": dict(
        num_hidden_layers=80, num_attention_heads=64, hidden_size=8192, intermediate_size=28672, num_key_value_heads=8
    ),
    "tiny-llama-1.1b": dict(  # 969M
        num_hidden_layers=22, num_attention_heads=32, hidden_size=2048, intermediate_size=5632, num_key_value_heads=4
    ),
    "phi": dict(
        num_hidden_layers=24,
        num_attention_heads=32,
        hidden_size=2048,
        intermediate_size=8192,
        partial_rotary_factor=0.5,
        bias=True,
        vocab_size=51200,
        norm_type="layer_norm",
        mlp_type="gelu_new",
        parallel_attn_mlp=True,
    ),
    "x-small-qwen": dict(num_hidden_layers=14, num_attention_heads=8,
        hidden_size=1024, intermediate_size=4096,
        vocab_size=151655, tie_word_embeddings=True),
}


class Llama(nn.Module):
    def __init__(self, variant: str, lora: bool = False):
        super().__init__()

        if variant == "smollm":
            # Pretrained SmolLM-360M — resolve relative to repo root
            import os
            smollm_dir = os.environ.get(
                "SMOLLM_DIR",
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "smollm"),
            )
            smollm_dir = os.path.abspath(smollm_dir)
            hf_model = AutoModelForCausalLM.from_pretrained(
                smollm_dir, torch_dtype=torch.bfloat16
            )
            self.model = hf_model.model  # inner LlamaModel
            # SmolLM has tie_word_embeddings=True — lm_head.weight IS embed_tokens.weight.
            # Create a separate lm_head copy so configure_params_groups can find it.
            _dtype = next(hf_model.parameters()).dtype
            self.lm_head = nn.Linear(
                hf_model.config.hidden_size,
                hf_model.config.vocab_size,
                bias=False,
                device=hf_model.device,
                dtype=_dtype,
            )
            self.lm_head.weight.data.copy_(hf_model.lm_head.weight.data)
            self.tokenizer = AutoTokenizer.from_pretrained(smollm_dir)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.vocab_size = hf_model.config.vocab_size
            self.hidden_size = hf_model.config.hidden_size
            self.max_position_embeddings = hf_model.config.max_position_embeddings
            self._dtype = next(hf_model.parameters()).dtype
        else:
            config_overrides = CONFIGS[variant].copy()
            configuration = LlamaConfig(**config_overrides)
            self.model = LlamaModel(configuration)
            if variant == "x-small-qwen":
                self.tokenizer = AutoTokenizer.from_pretrained(
                    "OpenGVLab/InternVL2-1B", trust_remote_code=True
                )
                if self.tokenizer.bos_token is None:
                    self.tokenizer.bos_token = '<|im_start|>'
                    self.tokenizer.bos_token_id = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
            else:
                self.tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if lora:
                from peft import get_peft_model
                from peft import LoraConfig, TaskType
                peft_config = LoraConfig(
                    inference_mode=False,
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.1,
                    target_modules="all-linear"
                )
                self.model = get_peft_model(self.model, peft_config)
                self.model.print_trainable_parameters()

            self.vocab_size = self.model.config.vocab_size
            self.hidden_size = self.model.config.hidden_size
            self.max_position_embeddings = self.model.config.max_position_embeddings
            self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
            if variant == "x-small-qwen":
                self.lm_head.weight = self.model.embed_tokens.weight  # tie
            self._dtype = torch.float32

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    def forward(self,
        embeddings: Tensor,
        attention_mask: Tensor = None,
        return_dict: bool = True,
    ) -> Tensor:

        outputs = self.model(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=return_dict
        )
        outputs = outputs.hidden_states[-1]

        return outputs

    def forward_with_logits(self,
        embeddings: Tensor,
        attention_mask: Tensor = None,
    ):
        """Returns (hidden_states, logits). logits = lm_head(hidden)."""
        outputs = self.model(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        logits = self.lm_head(hidden)
        return hidden, logits

    def forward_with_cache(self, embeddings, past_key_values=None):
        """Forward that returns (hidden_states_last_layer, past_key_values)."""
        outputs = self.model(
            inputs_embeds=embeddings,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True
        )
        return outputs.hidden_states[-1], outputs.past_key_values

    def sample_categorical(
        self,
        logits: Tensor,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        restrict_tokens: Optional[Tuple[int, int]] = None,
    ):
        if restrict_tokens is not None:
            logits[..., : restrict_tokens[0]] = -float("inf")
            logits[..., restrict_tokens[0] + restrict_tokens[1] :] = -float("inf")

        if temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=False)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            pivot = v.select(-1, -1).unsqueeze(-1)
            logits = torch.where(logits < pivot, -float("inf"), logits)

        temperature = max(temperature, 1e-9)
        logits = logits / temperature

        if top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            mask = (cumulative_probs > top_p).roll(shifts=1, dims=-1)
            mask[..., 0] = False
            logits[mask.gather(-1, sorted_indices.argsort(-1))] = -float("inf")

        return torch.multinomial(logits.softmax(dim=-1), 1).squeeze(-1)

    def greedy_sample(
        self,
        input_embeds: Tensor,
        inputs_mask: Optional[Tensor] = None,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
        cache_offset: int = 0,
        input_embed_matrix: Optional[Tensor] = None,
        logit_matrix: Optional[Tensor] = None,
        restrict_tokens: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Tensor, int]:

        if input_embed_matrix is None:
            if self.model.embed_tokens is None:
                raise ValueError(
                    "No input embeddings available because the model doesn't define a vocab. "
                    "Please provide input_embed_matrix. "
                )
            input_embed_matrix = self.model.embed_tokens.weight
        if logit_matrix is None:
            if self.lm_head is None:
                raise ValueError(
                    "No logit matrix available because the model doesn't define a vocab. "
                    "Please provide logit_matrix. "
                )
            logit_matrix = self.lm_head.weight

        sampled_tokens = torch.empty((input_embeds.size(0), max_new_tokens), device=input_embeds.device, dtype=torch.long)
        if eos_token_id is not None:
            sampled_tokens.fill_(eos_token_id)

        # Step 0: first forward on the full prefix, get KV cache
        hidden0, past_key_values = self.forward_with_cache(embeddings=input_embeds)
        last_hidden_state = hidden0[:, -1]

        incomplete_seq_mask = torch.ones(input_embeds.size(0), dtype=torch.bool, device=input_embeds.device)
        for i in range(max_new_tokens):
            logits = F.linear(last_hidden_state, logit_matrix)
            next_token = self.sample_categorical(
                logits, temperature=temperature, top_k=top_k, top_p=top_p, restrict_tokens=restrict_tokens
            )
            sampled_tokens[incomplete_seq_mask, i] = next_token[incomplete_seq_mask]

            if eos_token_id is not None:
                incomplete_seq_mask = sampled_tokens[:, i] != eos_token_id
                if not incomplete_seq_mask.any():
                    sampled_tokens = sampled_tokens[:, : i + 1]
                    break

            # Step i+1: forward only the new token with KV cache
            x = F.embedding(next_token.unsqueeze(1), input_embed_matrix)
            hidden, past_key_values = self.forward_with_cache(embeddings=x, past_key_values=past_key_values)
            last_hidden_state = hidden[:, -1]

        return sampled_tokens, input_embeds


if __name__ == "__main__":
    model = Llama("x-small", False)
    print(model)
