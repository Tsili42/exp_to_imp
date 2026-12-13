"""GPT-2-style decoder with recurrent or independent transformer blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def pooled_attention_stats(q, k, scale):
    """Pre-dropout H(mean_heads A) in nats and diagonal mass, [2, time].

    Reconstruct only the auxiliary branch from the same Q/K as causal SDPA.
    Its value path and dropout RNG stay unchanged. Keep the original scale even
    for padded CUDA heads. Average over examples *after* taking row entropy.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        if q.dtype in (torch.float16, torch.bfloat16):
            q, k = q.float(), k.float()
        t = q.size(-2)
        scores = q @ k.transpose(-2, -1)
        future = torch.ones(t, t, device=q.device, dtype=torch.bool).triu_(1)
        scores.mul_(scale).masked_fill_(future, float('-inf'))
        p = scores.softmax(dim=-1).mean(dim=1)  # [batch, query, key]
        # Clamp only inside the logarithm: masked entries contribute exactly 0.
        entropy = -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
        diagonal = p.detach().diagonal(dim1=-2, dim2=-1)
        return torch.stack((entropy.mean(0), diagonal.mean(0)))


def short_causal_attention(q, k, v, scale, dropout_p):
    """Explicit SDPA on short training rows [batch, heads, time, head_dim].

    A recursive batch contains thousands of 4–12-token rows. Here the fused
    CUDA kernel spends most of its time on empty tiles. Accumulate both
    dot products and softmax in FP32 for bf16/fp16 inputs. No row packing,
    inter-frame interactions, extra weights, head pooling or mask changes.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dtype = q.dtype
        if dtype in (torch.bfloat16, torch.float16):
            q, k, v = q.float(), k.float(), v.float()
        t = q.size(-2)
        future = torch.ones(t, t, device=q.device, dtype=torch.bool).triu_(1)
        scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * scale
        probs = scores.masked_fill(future, float('-inf')).softmax(-1)
        weights = F.dropout(probs, p=dropout_p, training=True)
        return (weights.unsqueeze(-1) * v.unsqueeze(-3)).sum(-2).to(dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.short_rows = False  # opt-in training kernel only; never used in eval
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, attention_stats=None):
        b, t, w = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        if self.short_rows and self.training and t <= 12 and self.head_dim == 4 and attention_stats is None:
            q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
            y = short_causal_attention(q, k, v, self.scale, self.dropout)
            return self.resid_drop(self.out_proj(y.transpose(1, 2).reshape(b, t, w)))
        # Align tiny CUDA heads for fused SDPA. Padding only the activations
        # preserves the projected subspace; use the *unpadded* softmax scale.
        if qkv.is_cuda and self.head_dim % 8:
            qkv = F.pad(qkv, (0, -self.head_dim % 8))
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
        if attention_stats is not None:
            attention_stats.append(pooled_attention_stats(q, k, self.scale))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scale,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y[..., :self.head_dim].transpose(1, 2).reshape(b, t, w)
        return self.resid_drop(self.out_proj(y))


class RMSNorm(nn.Module):
    """Per-token RMS normalisation over features with a learned per-channel gain (init 1)."""

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class MoE(nn.Module):
    """Switch-style top-1 mixture of experts replacing the dense MLP.

    Each expert has the dense MLP's shape (width -> mlp -> width), so every token activates exactly
    the parameters of one dense MLP plus the router (width x experts). The expert output is scaled
    by its router probability (as in Switch Transformer), which is how the router gets gradient.
    No capacity limit: no token is dropped. `last_aux` holds the Switch load-balancing loss
    E * sum_e f_e * P_e of the latest call (f_e: fraction of tokens sent to e, P_e: mean router prob);
    `last_load` holds f (detached)."""

    def __init__(self, width, mlp, experts):
        super().__init__()
        self.experts = experts
        self.router = nn.Linear(width, experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(experts, width, mlp))
        self.b1 = nn.Parameter(torch.zeros(experts, mlp))
        self.w2 = nn.Parameter(torch.empty(experts, mlp, width))
        self.b2 = nn.Parameter(torch.zeros(experts, width))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)
        self.last_aux = None
        self.last_load = None

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = F.softmax(self.router(flat).float(), dim=-1)
        gate, idx = probs.max(dim=-1)
        load = torch.bincount(idx, minlength=self.experts)
        frac = load.float() / idx.numel()
        self.last_aux = self.experts * (frac.detach() * probs.mean(0)).sum()
        self.last_load = frac.detach()
        order = idx.argsort()
        chunks = flat[order].split(load.tolist())
        outs = [F.gelu(c @ self.w1[e] + self.b1[e], approximate="tanh") @ self.w2[e] + self.b2[e]
                for e, c in enumerate(chunks)]
        y = torch.empty((flat.size(0), shape[-1]), dtype=outs[0].dtype, device=flat.device)
        y[order] = torch.cat(outs)
        return (y * gate.unsqueeze(-1).to(y.dtype)).reshape(shape)


class Block(nn.Module):
    def __init__(self, width, heads, mlp, dropout, experts=0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads, dropout)
        self.ln_2 = nn.LayerNorm(width)
        self.moe = MoE(width, mlp, experts) if experts else None
        if not experts:
            self.fc = nn.Linear(width, mlp)
            self.out_proj = nn.Linear(mlp, width)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, attention_stats=None):
        x = x + self.attn(self.ln_1(x), attention_stats=attention_stats)
        if self.moe is not None:
            return x + self.resid_drop(self.moe(self.ln_2(x)))
        # The tanh approximation is GPT-2's gelu_new.
        h = F.gelu(self.fc(self.ln_2(x)), approximate="tanh")
        return x + self.resid_drop(self.out_proj(h))


class Decoder(nn.Module):
    def __init__(self, vocab, context, width=512, heads=128, mlp=2048,
                 loops=4, tied=True, dropout=0.1, layers_per_loop=1, input_injection='none', experts=0,
                 loop_norm='none'):
        super().__init__()
        if experts < 0 or experts == 1:
            raise ValueError("experts must be 0 (dense MLP) or >= 2")
        self.experts = experts
        if min(vocab, context, width, heads, mlp, loops, layers_per_loop) < 1 or width % heads:
            raise ValueError("dimensions must be positive and width divisible by heads")
        self.context = context
        self.loops = loops  # configured maximum, also fixes the residual init scale
        self.active_loops = loops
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
        # Loop norm: one RMSNorm, shared by all passes, applied per token to the output of a loop pass
        # only when another pass follows. Pre-norms inside the block and the final ln_f are unchanged.
        if loop_norm not in ('none', 'rms'):
            raise ValueError("loop_norm must be 'none' or 'rms'")
        self.loop_norm = RMSNorm(width) if loop_norm == 'rms' else None
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(context, width)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(width, heads, mlp, dropout, experts) for _ in range(layers_per_loop if tied else self.unrolled_depth)
        )
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.apply(self._init_weights)
        # GPT-2 residual-branch scaling uses effective (unrolled) depth.
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, std=0.02 / math.sqrt(2 * self.unrolled_depth))
            if block.moe is None:
                nn.init.normal_(block.out_proj.weight, std=0.02 / math.sqrt(2 * self.unrolled_depth))
            else:
                nn.init.normal_(block.moe.w2, std=0.02 / math.sqrt(2 * self.unrolled_depth))
        self.lm_head.weight = self.wte.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        # nn.LayerNorm defaults to unit scale and zero bias.

    def set_active_loops(self, passes):
        if not 1 <= passes <= self.loops or (not self.tied and passes != self.loops):
            raise ValueError('variable pass counts require a tied stack and 1 <= passes <= loops')
        self.active_loops = passes

    def forward(self, ids, return_hidden=False, *, attention_stats=None, position_ids=None):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.context:
            raise ValueError("ids must be [batch,time] with 0 < time <= context")
        if position_ids is None:
            position_ids = torch.arange(ids.size(1), device=ids.device)
        elif position_ids.shape not in (ids.shape, ids.shape[1:]):
            raise ValueError('position_ids must be [time] or match ids')
        x0 = x = self.emb_drop(self.wte(ids) + self.wpe(position_ids))
        # Two layers × four loops means A,B,A,B,A,B,A,B (A and B are distinct).
        depth = self.active_loops * self.layers_per_loop
        for i in range(depth):
            if self.inject_alpha is not None and i > 0 and i % self.layers_per_loop == 0:
                x = x + self.inject_alpha * x0
            block = self.blocks[i % self.layers_per_loop if self.tied else i]
            x = block(x, attention_stats=attention_stats)
            if self.loop_norm is not None and i % self.layers_per_loop == self.layers_per_loop - 1 \
                    and i < depth - 1:
                x = self.loop_norm(x)
            if block.moe is not None:
                aux = block.moe.last_aux if i == 0 else aux + block.moe.last_aux
                load = block.moe.last_load if i == 0 else load + block.moe.last_load
        if self.experts:
            # Mean over passes, so the coefficient does not scale with depth.
            self.moe_aux, self.moe_load = aux / depth, load / depth
        h = self.ln_f(x)
        return (self.lm_head(h), h) if return_hidden else self.lm_head(h)
