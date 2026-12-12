"""Perceiver Resampler — compress a long sequence into a fixed number of latent queries."""

import torch
from torch import nn


class PerceiverLayer(nn.Module):
    """Cross-attention from learnable queries into a key-value sequence, + FFN."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor):
        # q: [B, Q, D], kv: [B, N, D]
        q_norm = self.norm_q(q)
        kv_norm = self.norm_kv(kv)
        out, _ = self.attn(query=q_norm, key=kv_norm, value=kv_norm)
        q = q + out
        q = q + self.ffn(self.norm_ffn(q))
        return q


class PerceiverResampler(nn.Module):
    """Compress a variable-length sequence into `num_queries` latent tokens."""

    def __init__(self, dim: int, num_queries: int = 64, num_heads: int = 8, num_layers: int = 1):
        super().__init__()
        self.num_queries = num_queries
        self.query = nn.Parameter(torch.randn(num_queries, dim) * dim ** -0.5)
        self.layers = nn.ModuleList([
            PerceiverLayer(dim, num_heads) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor):
        # x: [B, N, D]
        B = x.size(0)
        q = self.query.unsqueeze(0).expand(B, -1, -1)   # [B, Q, D]
        for layer in self.layers:
            kv = torch.cat([q, x], dim=1)                # [B, Q+N, D]  refreshed with current q
            q = layer(q, kv)
        return q                                           # [B, Q, D]
