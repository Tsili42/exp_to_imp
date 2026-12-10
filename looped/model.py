"""GPT-2-style decoder with recurrent or independent transformer blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, w = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        # Align tiny CUDA heads for fused SDPA. Padding only the activations
        # preserves the projected subspace; use the *unpadded* softmax scale.
        if qkv.is_cuda and self.head_dim % 8:
            qkv = F.pad(qkv, (0, -self.head_dim % 8))
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scale,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y[..., :self.head_dim].transpose(1, 2).reshape(b, t, w)
        return self.resid_drop(self.out_proj(y))


class Block(nn.Module):
    def __init__(self, width, heads, mlp, dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads, dropout)
        self.ln_2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, mlp)
        self.out_proj = nn.Linear(mlp, width)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        # The tanh approximation is GPT-2's gelu_new.
        h = F.gelu(self.fc(self.ln_2(x)), approximate="tanh")
        return x + self.resid_drop(self.out_proj(h))


class Decoder(nn.Module):
    def __init__(self, vocab, context, width=512, heads=128, mlp=2048,
                 loops=4, tied=True, dropout=0.1, layers_per_loop=1, input_injection='none'):
        super().__init__()
        if min(vocab, context, width, heads, mlp, loops, layers_per_loop) < 1 or width % heads:
            raise ValueError("dimensions must be positive and width divisible by heads")
        self.context = context
        self.loops = loops
        self.layers_per_loop = layers_per_loop
        self.unrolled_depth = layers_per_loop * loops
        self.tied = tied
        if input_injection not in ('none', 'scalar'):
            raise ValueError("input_injection must be 'none' or 'scalar'")
        self.input_injection = input_injection
        # Input injection: every loop pass after the first reads h + alpha * x0, where x0 is the
        # (post-dropout) token+position embedding. One scalar shared by all passes, initialised to
        # zero, so at initialisation the model is exactly the plain looped model.
        self.inject_alpha = nn.Parameter(torch.zeros(())) if input_injection == 'scalar' else None
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(context, width)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(width, heads, mlp, dropout) for _ in range(layers_per_loop if tied else self.unrolled_depth)
        )
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.apply(self._init_weights)
        # GPT-2 residual-branch scaling uses effective (unrolled) depth.
        for block in self.blocks:
            for proj in (block.attn.out_proj, block.out_proj):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * self.unrolled_depth))
        self.lm_head.weight = self.wte.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        # nn.LayerNorm defaults to unit scale and zero bias.

    def forward(self, ids):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.context:
            raise ValueError("ids must be [batch,time] with 0 < time <= context")
        pos = torch.arange(ids.size(1), device=ids.device)
        x0 = x = self.emb_drop(self.wte(ids) + self.wpe(pos))
        # Two layers × four loops means A,B,A,B,A,B,A,B (A and B are distinct).
        for i in range(self.unrolled_depth):
            if self.inject_alpha is not None and i > 0 and i % self.layers_per_loop == 0:
                x = x + self.inject_alpha * x0
            x = self.blocks[i % self.layers_per_loop if self.tied else i](x)
        return self.lm_head(self.ln_f(x))
