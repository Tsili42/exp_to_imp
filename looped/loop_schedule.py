"""Depth curricula for one tied block under left removal."""


def progressive_passes(stage: int, horizon: int, cap: int = 4) -> int:
    """Number of block applications, not number of *extra* applications.

    q_stage is the first state that must be generated, composing `stage` input
    operations. Partition the whole horizon as a balanced binary tree, with the
    larger half on the left. The nested leftmost subtree spans, from bottom up,
    are the reverse of [T, ceil(T/2), ceil(T/4), ..., 1]. Pick the shallowest
    level covering the current prefix, with at least one pass and at most cap.
    This is a scheduling heuristic, not a theorem for learned tied weights.
    """
    if not (1 <= stage <= horizon) or cap < 1:
        raise ValueError('expected 1 <= stage <= horizon and cap >= 1')
    spans = [horizon]
    while spans[-1] > 1:
        spans.append((spans[-1] + 1) // 2)
    depth = next(i for i, span in enumerate(reversed(spans)) if stage <= span)
    return min(cap, max(1, depth))
