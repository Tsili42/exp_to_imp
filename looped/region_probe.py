"""Paired regional distribution shifts for the first prediction after q_0."""

import math

import torch

if __package__:
    from .data import _symbols
else:  # Support unittest discovery from the looped/ directory.
    from data import _symbols


def _predict(model, x, n, k):
    prompt = torch.cat((x, x.new_full((len(x), 1), n)), dim=1)
    output = model(prompt)
    pred = getattr(output, 'logits', output)[:, -1].argmax(-1)
    raw_sum = x[:, :k].sum(1)
    return pred, pred == n + raw_sum.remainder(n), raw_sum


def _validate(n, T, k, examples, batch_size):
    if not (n >= 2 and 1 <= k <= T and examples >= 1 and batch_size >= 1):
        raise ValueError('expected n>=2, 1<=k<=T, examples>=1 and batch_size>=1')


@torch.no_grad()
def region_probe(model, n, T, k, device, examples, batch_size, seed):
    """Score first-token predictions against n + sum(symbols[:k]) % n.

    A common uniform row and one Binomial(n-1,p) row per p are spliced
    at k. Flips compare token IDs with the reference; correct_to_wrong and
    wrong_to_correct compare correctness under each row's own label. Only
    suffix_only fixes both the entire prefix and the label by construction.
    At k=T, identical_to names the matching region (same p for prefix_only).
    Supply the same seed, device, sample count and batch size across arms.
    """
    _validate(n, T, k, examples, batch_size)
    probs = (.2, .8)
    regions = ('prefix_only', 'suffix_only', 'both')
    keys = [(None, 'uniform')] + [(p, region) for p in probs for region in regions]
    gen = torch.Generator(device=device).manual_seed(seed)
    totals = torch.zeros((len(keys), 5), dtype=torch.long, device=device)

    def predict(x):
        return _predict(model, x, n, k)

    was_training = model.training
    model.eval()
    try:
        for start in range(0, examples, batch_size):
            B = min(batch_size, examples - start)
            u = _symbols(n, T, B, device, gen, None)
            ref = predict(u)
            results = [ref]
            for p in probs:
                b = _symbols(n, T, B, device, gen, p)
                if k == T:
                    # Empty suffix: no additional inference or independent draws.
                    both = predict(b)
                    results.extend((both, ref, both))
                else:
                    results.extend((predict(torch.cat((b[:, :k], u[:, k:]), dim=1)),
                                    predict(torch.cat((u[:, :k], b[:, k:]), dim=1)),
                                    predict(b)))
            for i, (pred, ok, raw_sum) in enumerate(results):
                ref_pred, ref_ok, _ = ref
                totals[i] += torch.stack((ok.sum(), (ref_pred != pred).sum(),
                                          (ref_ok & ~ok).sum(), (~ref_ok & ok).sum(),
                                          raw_sum.sum()))
    finally:
        model.train(was_training)

    rows = []
    for (p, region), (hits, flips, losses, gains, sum_raw) in zip(keys, totals.tolist()):
        alias = {'suffix_only': 'uniform', 'both': 'prefix_only'}.get(region) if k == T else None
        rows.append(dict(k=k, p=p, region=region, n_eval=examples, correct=hits,
                         acc=hits/examples, pred_flips=flips, pred_flip_rate=flips/examples,
                         correct_to_wrong=losses, wrong_to_correct=gains,
                         mean_raw_prefix_sum=sum_raw/examples, identical_to=alias))
    return rows


@torch.no_grad()
def drift_probe(model, n, T, k, device, examples, batch_size, seed):
    """Shift the expected raw prefix sum by z uniform-reference SDs.

    The prefix draws are iid Binomial(n-1,p_k); a uniform suffix is shared
    across feasible z values per batch. This matches the *mean shift*, not
    the distribution or the variance of a uniform prefix.
    """
    _validate(n, T, k, examples, batch_size)
    rows = []
    for z in (-2, -1, 1, 2):
        # Cancel n-1 before the sqrt; feasible boundary probabilities are exact.
        pk = .5 + math.copysign(math.sqrt(z*z*(n+1) / (12*(n-1)*k)), z)
        rows.append(dict(k=k, z=z, p_k=pk, skipped=not 0 <= pk <= 1,
                         n_eval=0, correct=0, acc=None, mean_raw_prefix_sum=None))
    active = [(i, row['p_k']) for i, row in enumerate(rows) if not row['skipped']]
    gen = torch.Generator(device=device).manual_seed(seed)
    totals = torch.zeros((len(rows), 2), dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, examples, batch_size):
            B = min(batch_size, examples - start)
            suffix = _symbols(n, T-k, B, device, gen, None)
            for i, pk in active:
                prefix = _symbols(n, k, B, device, gen, pk)
                _, ok, raw = _predict(model, torch.cat((prefix, suffix), dim=1), n, k)
                totals[i] += torch.stack((ok.sum(), raw.sum()))
    finally:
        model.train(was_training)
    for row, (hits, sum_raw) in zip(rows, totals.tolist()):
        if not row['skipped']:
            row.update(n_eval=examples, correct=hits, acc=hits/examples,
                       mean_raw_prefix_sum=sum_raw/examples)
    return rows
