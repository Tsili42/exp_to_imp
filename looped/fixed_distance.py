"""First-state accuracy at fixed standardized distances under the IID uniform C_n law."""
import math
import random

import torch


Z_SCORES = (-2, -1, 0, 1, 2)


def _completion_counts(n, k):
    """ways[length][s] counts ordered strings of length `length` summing to s."""
    ways = [[1]]
    for length in range(1, k + 1):
        prev = ways[-1]
        row = []
        window = 0
        for s in range(length * (n - 1) + 1):
            if s < len(prev):
                window += prev[s]
            if 0 <= s - n < len(prev):
                window -= prev[s - n]
            row.append(window)
        ways.append(row)
    return ways


def _unrank(n, ways, total, rank):
    """Map one uniform integer rank bijectively to a prefix, in lexicographic order."""
    prefix = []
    for length in reversed(range(len(ways) - 1)):
        counts = ways[length]
        for digit in range(max(0, total - len(counts) + 1), min(n - 1, total) + 1):
            block = counts[total - digit]
            if rank < block:
                prefix.append(digit)
                total -= digit
                break
            rank -= block
    return prefix


def _condition(n, T, k, z):
    maximum = k * (n - 1)
    variance12 = k * (n * n - 1)
    sigma = math.sqrt(variance12 / 12)
    target = maximum / 2 + z * sigma
    row = dict(n=n, T=T, k=k, z=z, target_sum=target, sums_by_residue=[],
               realized_z_by_residue=[], n_by_residue=[], n_eval=0, correct=0,
               acc=None, skip_reason=None)

    # Exact bounds for twice the target = maximum + z * sqrt(variance12 / 3).
    # Using integers avoids a spurious skip at an endpoint, or a flipped tie.
    rad = z * z * variance12
    lo = math.isqrt(rad // 3)
    hi = lo if 3 * lo * lo == rad else lo + 1
    floor2, ceil2 = (maximum - hi, maximum - lo) if z < 0 else (maximum + lo, maximum + hi)
    if floor2 < 0 or ceil2 > 2 * maximum:
        row['skip_reason'] = 'target_outside_support'
        return row

    for r in range(n):
        # Find smallest j for which target <= midpoint(r+j*n, r+(j+1)*n).
        # Ties thus favor the lower sum. Restrict to feasible sums of this residue.
        j = -((2 * r + n - ceil2) // (2 * n))
        s = r + n * min(max(j, 0), (maximum - r) // n)
        row['sums_by_residue'].append(s)
        row['realized_z_by_residue'].append((s - maximum / 2) / sigma)
    return row


@torch.no_grad()
def fixed_distance_probe(model, n, T, k, device, examples, batch_size, seed):
    """Return five JSON-ready rows. `examples` is per supported z, not per residue.

    Supply the same seed across arms for paired prompts. Caller controls eval mode
    and precision. A skipped condition has null accuracy and no selected sums.
    """
    if n < 2 or not 1 <= k <= T or min(examples, batch_size) < 1:
        raise ValueError('Require n >= 2, 1 <= k <= T, positive examples and batch_size')
    ways = _completion_counts(n, k)
    rows = []
    for z in Z_SCORES:
        row = _condition(n, T, k, z)
        rows.append(row)
        if row['skip_reason']:
            continue
        # Python's string seed is stable across processes (unlike hash()).
        rng = random.Random(f'fixed-distance-v1:{seed}:{n}:{T}:{k}:{z}')
        offset = rng.randrange(n)
        counts = [0] * n
        hits = torch.zeros((), dtype=torch.long, device=device)
        for start in range(0, examples, batch_size):
            prompts = []
            labels = []
            for i in range(start, min(start + batch_size, examples)):
                residue = (i + offset) % n
                s = row['sums_by_residue'][residue]
                prefix = _unrank(n, ways, s, rng.randrange(ways[k][s]))
                prompts.append(prefix + [rng.randrange(n) for _ in range(T - k)] + [n])
                labels.append(n + residue)
                counts[residue] += 1
            tokens = torch.tensor(prompts, dtype=torch.long, device=device)
            pred = model(tokens)[:, -1].argmax(-1)
            hits += (pred == torch.tensor(labels, dtype=torch.long, device=device)).sum()
        correct = hits.item()
        row.update(n_eval=examples, n_by_residue=counts, correct=correct, acc=correct / examples)
    return rows
