"""Version B: balanced recursive CoT, contracting one node per stage.

A local frame is a *batch row*, not a span of a shared attention context.
All arguments, including returned state IDs, enter via the ordinary token and
local position embeddings. No hidden state or KV cache crosses a frame boundary.
"""
from functools import lru_cache
from typing import NamedTuple

import torch


class Frame(NamedTuple):
    start: int  # zero-based, inclusive
    stop: int   # exclusive
    args: tuple  # columns of [raw symbols | remaining returns in execution order]


@lru_cache(maxsize=128)
def frames(T, stage):
    """Order internal spans by (length, left endpoint); root is always last."""
    if not 1 <= stage < T:
        raise ValueError('recursive-left requires T >= 2 and 1 <= stage <= T-1')
    children = {}

    def split(lo, hi):
        if hi - lo > 1:
            mid = (lo + hi) // 2
            children[lo, hi] = ((lo, mid), (mid, hi))
            split(lo, mid)
            split(mid, hi)

    split(0, T)
    ordered = sorted(children, key=lambda s: (s[1] - s[0], s[0]))
    # Expand a removed child in place. A surviving child contributes *only*
    # its discrete answer; a leaf contributes the original input symbol.
    sources = {(j, j+1): (j,) for j in range(T)}
    active = []
    for rank, span in enumerate(ordered, 1):
        left, right = children[span]
        args = sources[left] + sources[right]
        if rank < stage:
            sources[span] = args
        else:
            sources[span] = (T + len(active),)
            active.append(Frame(*span, args))
    return tuple(active)


@lru_cache(maxsize=128)
def _indices(T, stage, device):
    """Stage-constant gathers. Last source column (-1) is the q0 query/pad."""
    plan = frames(T, stage)
    width = max(len(f.args) + 1 + int(f is plan[-1]) for f in plan)
    take = torch.full((len(plan), width), -1, dtype=torch.long)
    for i, f in enumerate(plan):
        take[i, :len(f.args)] = torch.tensor(f.args)
    # Only the root also predicts EOS, conditioned on the teacher root token.
    take[-1, len(plan[-1].args) + 1] = T + len(plan) - 1
    return tuple(x.to(device) for x in (
        torch.tensor([f.start for f in plan]), torch.tensor([f.stop for f in plan]),
        take, torch.arange(len(plan)), torch.tensor([len(f.args) for f in plan])))


def teacher_frames(symbols, n, stage):
    """One CE target per active node plus one EOS per tree. Right pads are causal and ignored."""
    B, T = symbols.shape
    start, stop, take, rows, queries = _indices(T, stage, symbols.device)
    prefix = torch.cat((symbols.new_zeros((B, 1)), symbols.cumsum(1)), dim=1)
    returns = n + (prefix[:, stop] - prefix[:, start]).remainder(n)
    tokens = torch.cat((symbols, returns, symbols.new_full((B, 1), n)), dim=1)
    x = tokens[:, take]  # [B, frames, local positions], no cross-row attention
    y = torch.full_like(x, -1)
    y[:, rows, queries] = returns
    y[:, -1, len(frames(T, stage)[-1].args) + 1] = 2*n
    return x.flatten(0, 1), y.flatten(0, 1), returns[:, -1]


def prompt(tokens, frame, n):
    """A fresh local prompt built from raw IDs and previously generated IDs only."""
    args = tokens[:, list(frame.args)]
    return torch.cat((args, tokens.new_full((len(tokens), 1), n)), dim=1)
