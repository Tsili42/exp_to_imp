"""Balanced recursive CoT: separate the removal order from the execution order.

A frame is a *batch row*, not a span of a shared attention context. All
arguments, including returned state IDs, are embedded from scratch. No
hidden state or KV cache crosses a frame boundary.
"""
from collections import deque
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.nn import functional as F


RECURSIVE_CURRICULA = ('recursive-left', 'recursive-top-down')


def position_mode(curriculum, requested=None):
    """Old checkpoints and recursive-left use local positions unless opted in."""
    if requested is None:
        return 'endpoint' if curriculum == 'recursive-top-down' else 'local'
    if requested not in ('local', 'endpoint'):
        raise ValueError('recursive positions must be local or endpoint')
    if requested == 'endpoint' and curriculum not in RECURSIVE_CURRICULA:
        raise ValueError('endpoint positions require a recursive curriculum')
    return requested


class Frame(NamedTuple):
    start: int  # zero-based, inclusive
    stop: int   # exclusive
    args: tuple  # columns of [raw symbols | remaining returns in execution order]


@lru_cache(maxsize=128)
def frames(T, stage, curriculum='recursive-left'):
    """Return active calls in dependency order, with the root last."""
    if curriculum not in RECURSIVE_CURRICULA or not 1 <= stage < T:
        raise ValueError('expected recursive curriculum, T >= 2 and 1 <= stage < T')
    # Insertion order is breadth-first, left to right within a level. Unlike
    # sorting by decreasing span length, this also specifies odd horizons.
    children = {}
    queue = deque([(0, T)])
    while queue:
        lo, hi = queue.popleft()
        if hi - lo > 1:
            mid = (lo + hi) // 2
            children[lo, hi] = ((lo, mid), (mid, hi))
            queue.extend(children[lo, hi])

    ordered = sorted(children, key=lambda s: (s[1] - s[0], s[0]))
    # Never remove the root. In top-down order all ancestors except the
    # root were removed earlier, and neither child was removed yet. Each
    # transition therefore replaces exactly one root operand with two.
    removal = list(children)[1:] if curriculum == 'recursive-top-down' else ordered[:-1]
    removed = set(removal[:stage - 1])
    # Execution is always bottom-up. Reindex surviving returns after each
    # removal; a removed node contributes its ordered operands, not its ID.
    sources = {(j, j+1): (j,) for j in range(T)}
    active = []
    for span in ordered:
        left, right = children[span]
        args = sources[left] + sources[right]
        if span in removed:
            sources[span] = args
        else:
            sources[span] = (T + len(active),)
            active.append(Frame(*span, args))
    return tuple(active)


def endpoint_prompts(T, plan):
    """Position IDs, not token IDs: each argument is anchored at its last leaf.

    Raw symbol j keeps j (zero-based); a re-embedded child [lo,hi) gets hi-1.
    q0 always uses T. Gaps in the position IDs do not insert visible tokens.
    """
    endpoints = tuple(range(T)) + tuple(f.stop - 1 for f in plan)
    return tuple(tuple(endpoints[col] for col in f.args) + (T,) for f in plan)


@lru_cache(maxsize=128)
def teacher_positions(T, stage, curriculum, batch_size, device):
    """Match teacher_frames' tree-major layout and ignored right padding."""
    rows = list(endpoint_prompts(T, frames(T, stage, curriculum)))
    rows[-1] += (T + 1,)  # the teacher root answer predicts EOS
    width = max(map(len, rows))
    padded = [row + (0,) * (width - len(row)) for row in rows]
    return torch.tensor(padded, dtype=torch.long, device=device).repeat(batch_size, 1)


@lru_cache(maxsize=128)
def _indices(T, stage, device, curriculum):
    """Stage-constant gathers. Last source column (-1) is the q0 query/pad."""
    plan = frames(T, stage, curriculum)
    width = max(len(f.args) + 1 + int(f is plan[-1]) for f in plan)
    take = torch.full((len(plan), width), -1, dtype=torch.long)
    for i, f in enumerate(plan):
        take[i, :len(f.args)] = torch.tensor(f.args)
    # Only the root also predicts EOS, conditioned on the teacher root token.
    take[-1, len(plan[-1].args) + 1] = T + len(plan) - 1
    return tuple(x.to(device) for x in (
        torch.tensor([f.start for f in plan]), torch.tensor([f.stop for f in plan]),
        take, torch.arange(len(plan)), torch.tensor([len(f.args) for f in plan])))


def teacher_frames(symbols, n, stage, curriculum='recursive-left'):
    """One CE target per active node plus one EOS per tree. Right pads are causal and ignored."""
    B, T = symbols.shape
    start, stop, take, rows, queries = _indices(T, stage, symbols.device, curriculum)
    prefix = torch.cat((symbols.new_zeros((B, 1)), symbols.cumsum(1)), dim=1)
    returns = n + (prefix[:, stop] - prefix[:, start]).remainder(n)
    tokens = torch.cat((symbols, returns, symbols.new_full((B, 1), n)), dim=1)
    x = tokens[:, take]  # [B, frames, local positions], no cross-row attention
    y = torch.full_like(x, -1)
    y[:, rows, queries] = returns
    y[:, -1, len(frames(T, stage, curriculum)[-1].args) + 1] = 2*n
    return x.flatten(0, 1), y.flatten(0, 1), returns[:, -1]


def top_down_loss(model, x, y, plan, position_ids=None):
    """CE before the last contraction, without running the block on child padding.

    Only the root grows. All other rows are exactly [left, right, q0].
    Reduce all supervised tokens together, not the mean of two group means.
    """
    # Verify the slicing assumptions from the CPU plan, without a GPU sync.
    if (len(plan) < 2 or any(len(f.args) != 2 for f in plan[:-1])
            or len(plan[-1].args) + 2 != x.size(1)):
        raise ValueError('top_down_loss requires binary children and an unpadded root')

    def split(z):
        trees = z.unflatten(0, (-1, len(plan)))
        return trees[:, :-1, :3].reshape(-1, 3), trees[:, -1]

    child_x, root_x = split(x)
    child_y, root_y = split(y)
    child_pos, root_pos = split(position_ids) if position_ids is not None else (None, None)
    child_scores = model(child_x, position_ids=child_pos)[:, -1]
    root_scores = model(root_x, position_ids=root_pos)[:, -2:].flatten(0, 1)
    return F.cross_entropy(torch.cat((child_scores, root_scores)),
                           torch.cat((child_y[:, -1], root_y[:, -2:].flatten())))


def prompt(tokens, frame, n):
    """A fresh local prompt built from raw IDs and previously generated IDs only."""
    args = tokens[:, list(frame.args)]
    return torch.cat((args, tokens.new_full((len(tokens), 1), n)), dim=1)
