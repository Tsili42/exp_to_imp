"""Left removal on a frozen previous-stage teacher's own greedy rollouts."""
import torch
from torch.nn import functional as F

from .data import _symbols


def cached_logits(model, ids, offset, cache):
    """Prefill the prompt, then process one new token per call (dense untied, eval only).

    cache holds one contiguous K/V pair per layer. At decode time the one
    query sees the entire populated prefix, NOT an upper-left causal mask.
    """
    if model.training or model.tied or model.experts or (offset and ids.size(1) != 1):
        raise ValueError('expected a dense untied eval model and prompt or single decode token')
    B, L = ids.shape
    stop = offset + L
    x = model.wte(ids) + model.wpe.weight[offset:stop]
    for i, block in enumerate(model.blocks):
        attn = block.attn
        d = attn.head_dim
        qkv = attn.qkv(block.ln_1(x)).view(B, L, 3, attn.heads, d)
        if qkv.is_cuda and d % 8:
            qkv = F.pad(qkv, (0, -d % 8))
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
        if offset == 0:
            cache.append(q.new_empty((2, B, attn.heads, model.context, q.size(-1))))
        keys, values = cache[i].unbind(0)
        keys[:, :, offset:stop].copy_(k)
        values[:, :, offset:stop].copy_(v)
        y = F.scaled_dot_product_attention(q, keys[:, :, :stop], values[:, :, :stop],
                                           scale=attn.scale, is_causal=(offset == 0))
        x = x + attn.out_proj(y[..., :d].transpose(1, 2).reshape(B, L, -1))
        x = x + block.out_proj(F.gelu(block.fc(block.ln_2(x)), approximate='tanh'))
    return model.lm_head(model.ln_f(x[:, -1]))


@torch.no_grad()
def generate(model, symbols, n, stage):
    """Predict qhat_{k-1:T} without any oracle states. Count format overrides.

    Only the grammar (state slots then EOS) is given. No validity filter,
    resampling, oracle correction, or teacher forcing of intermediate states.
    """
    B, T = symbols.shape
    if not 2 <= stage <= T:
        raise ValueError('self-training starts at stage 2')
    prompt = torch.cat((symbols, symbols.new_full((B, 1), n)), dim=1)
    cache, trace, invalid = [], [], []
    logits = cached_logits(model, prompt, 0, cache)
    for j in range(T - stage + 2):
        state = logits[:, n:2*n].argmax(-1) + n
        invalid.append(logits.argmax(-1) != state)
        trace.append(state)
        logits = cached_logits(model, state[:, None], T + 1 + j, cache)
    return torch.stack(trace, 1), torch.stack(invalid, 1), logits.argmax(-1) != 2*n


def shifted_inputs(symbols, n, trace):
    """Remove the first *generated* state, never an input symbol or q0."""
    q0 = symbols.new_full((len(symbols), 1), n)
    return torch.cat((symbols, q0, trace[:, 1:]), dim=1)


def student_batch(inputs, n, T):
    y = torch.full_like(inputs, -1)
    y[:, T:-1] = inputs[:, T+1:]
    y[:, -1] = 2*n
    return inputs, y


def audit(inputs, n, T, stage, invalid, missed_eos):
    """Read-only comparison after generation. No label or weight depends on this."""
    symbols, pred = inputs[:, :T], inputs[:, T+1:]
    sums = symbols.cumsum(1)
    error = (pred - sums[:, stage-1:]) % n
    counts = torch.zeros((T*(n-1)+1, n), device=inputs.device, dtype=torch.long)
    counts.view(-1).scatter_add_(0, sums[:, -1]*n + error[:, -1], torch.ones_like(error[:, -1]))
    return dict(examples=len(inputs), correct_per_state=(error == 0).sum(0).tolist(),
                exact_suffix=(error == 0).all(1).sum().item(), final_offset_by_sum=counts.tolist(),
                invalid_state_slots=invalid.sum().item(), missed_eos=missed_eos.sum().item(),
                format_overrides=(invalid.any(1) | missed_eos).sum().item())


@torch.no_grad()
def make_stage(model, n, T, stage, steps, batch_size, device, generator, chunk=1024):
    """Materialize one pass before the next update. Preserve vanilla RNG grouping."""
    symbols = torch.cat([_symbols(n, T, batch_size, device, generator, None) for _ in range(steps)])
    training = model.training
    model.eval()
    try:
        pieces = [generate(model, s, n, stage) for s in symbols.split(chunk)]
    finally:
        model.train(training)
    trace, invalid, missed_eos = (torch.cat(parts) for parts in zip(*pieces))
    inputs = shifted_inputs(symbols, n, trace)
    report = audit(inputs, n, T, stage, invalid, missed_eos)
    return inputs.view(steps, batch_size, -1), report
