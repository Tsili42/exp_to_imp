"""Online unpadded C_n tasks: symbol x, state q_i = n + sum(x[:i]) % n, EOS = 2*n."""

from bisect import bisect_left

import torch


if __package__:
    from .recursive import RECURSIVE_CURRICULA, endpoint_prompts, frames, position_mode, prompt, teacher_frames
else:  # unittest discovery with looped/ on sys.path
    from recursive import RECURSIVE_CURRICULA, endpoint_prompts, frames, position_mode, prompt, teacher_frames


CURRICULA = ('left', 'right', 'inductive', 'none', 'cot') + RECURSIVE_CURRICULA


def _check(n, T, stage, curriculum):
    if n < 2 or T < 1 or not 1 <= stage <= T:
        raise ValueError('expected n >= 2, T >= 1 and 1 <= stage <= T')
    if curriculum not in CURRICULA:
        raise ValueError(f'unknown curriculum {curriculum!r}; expected one of {CURRICULA}')


def _symbols(n, T, B, device, generator, p):
    if B < 1:
        raise ValueError('batch size must be positive')
    if p is None:
        return torch.randint(n, (B, T), device=device, generator=generator)
    if not 0 <= p <= 1:
        raise ValueError('p must be a probability')
    # Each symbol is the sum of n-1 independent Bernoulli draws.
    return (torch.rand((B, T, n - 1), device=device, generator=generator) < p).sum(-1)


def batch(n, T, B, stage, curriculum, device, generator, p=None, *, mixture_generator=None):
    """Return (x, y, final_token), all long tensors, normally [B,L], [B,L], [B].

    Recursive curricula use B*(T-stage) independent rows for x and y, with
    right padding ignored in y. final_token always has one entry per tree.
    For endpoint positions, use recursive.teacher_positions with these rows.

    x starts with T symbols then q_0=n. Left exposes q_stage..q_T, right
    exposes q_1..q_(T-stage),q_T; cot always exposes all, none only q_T.
    Inductive stage k retains only q_k, q_(2k), ..., q_(floor(T/k)*k).
    final_token always represents q_T, independently of the retained trace.
    y is shifted one position, with symbol and q_0 targets masked to -1,
    and ends in EOS. p=None selects uniform ID, else Binomial(n-1,p).
    With a dedicated device-local mixture_generator (and p=None), always
    draw the same uniform base, then independently keep 80% of sequences
    in expectation. Replace the other 10% + 10% with iid Binomial(n-1,p)
    symbols, choosing p=.35 or p=.65 once for the entire sequence.
    """
    _check(n, T, stage, curriculum)
    if mixture_generator is not None:
        if p is not None:
            raise ValueError('p and mixture_generator are mutually exclusive')
        if mixture_generator is generator:
            raise ValueError('mixture_generator must be distinct from generator')
    symbols = _symbols(n, T, B, device, generator, p)
    if mixture_generator is not None:
        component = torch.rand((B, 1), device=device, generator=mixture_generator)
        probability = torch.where(component < .9, .35, .65)
        draws = torch.rand((B, T, n - 1), device=device, generator=mixture_generator)
        candidate = (draws < probability.unsqueeze(-1)).sum(-1)
        symbols = torch.where(component < .8, symbols, candidate)
    if curriculum in RECURSIVE_CURRICULA:
        return teacher_frames(symbols, n, stage, curriculum)
    states = symbols.cumsum(1).remainder_(n).add_(n)
    final = states[:, -1]
    if curriculum == 'left':
        trace = states[:, stage - 1:]
    elif curriculum == 'inductive':
        trace = states[:, stage - 1::stage]  # upstream linear_composition, unpadded
    elif curriculum == 'right':
        trace = torch.cat((states[:, :T - stage], states[:, -1:]), dim=1)
    elif curriculum == 'none':
        trace = states[:, -1:]
    else:
        trace = states
    x = torch.cat((symbols, symbols.new_full((B, 1), n), trace), dim=1)
    y = torch.empty_like(x)
    y[:, :T] = -1
    y[:, T:-1] = trace
    y[:, -1] = 2 * n
    return x, y, final


@torch.no_grad()
def evaluate(model, n, T, stage, curriculum, device, seed, examples=640, batch_size=128, p=None,
             *, expected_length=None, recursive_positions=None, offsets=None):
    """Greedy decode from symbols + q_0 (never from teacher states).

    Both recursive schedules generate one discrete state per non-root node
    before decoding the root. Invalid child returns fail that tree. While
    children remain, endpoint positions require model(..., position_ids=...).
    The fully contracted task always uses regular dense positions.
    Count all emitted tokens; strict direct answers require no child calls.
    For recursive traces, root_first_acc measures the first *root* prediction
    instead of first_acc; recursive_strict_acc requires qT then EOS at the root.
    model(tokens) must return logits [B,L,V] or an object with .logits;
    model.context or config.n_positions/max_position_embeddings sets the
    sliding window (default 2*T+1, the full-CoT input length).

    paper_acc: final token immediately before *first* EOS matches q_T.
    Only in dense decoding (including the fully contracted tree) can immediate
    EOS score if q_0==q_T, as in upstream model_utils.evaluate_model. With child
    calls, a premature EOS counts toward length and eos_rate, not accuracy.
    No EOS within 10*T+1 new tokens always scores zero.
    first_acc: first new token matches q_T (dense). strict_acc: q_T then EOS.
    mean_emitted_length counts new tokens including first EOS, or the cap
    if no EOS. eos_rate is the fraction emitting EOS before/at the cap.
    If expected_length is given, also report the fraction stopping at that
    length (including EOS), and the fraction doing so with the correct q_T.
    This never forces a length or changes the model input. All metrics use
    the full denominator, not just completed examples.
    """
    _check(n, T, stage, curriculum)
    # Optional paired diagnostic: -1 means invalid state or no EOS.
    if offsets is not None:
        if curriculum != 'left' or offsets.shape != (examples,) or offsets.dtype != torch.long:
            raise ValueError('offsets requires left removal and a long vector, one per example')
        offsets.fill_(-1)
    if examples < 1 or batch_size < 1:
        raise ValueError('examples and batch_size must be positive')
    cfg = getattr(model, 'config', None)
    ctx = getattr(model, 'context', None) or getattr(cfg, 'n_positions', None) or getattr(cfg, 'max_position_embeddings', 2*T+1)
    gen = torch.Generator(device=device).manual_seed(seed)
    eos, cap = 2*n, 10*T+1
    plan = frames(T, stage, curriculum) if curriculum in RECURSIVE_CURRICULA else ()
    children = max(0, len(plan) - 1)
    anchored = position_mode(curriculum, recursive_positions) == 'endpoint' and children > 0
    if anchored:
        if ctx < T + 2:
            raise ValueError('endpoint decoding needs a context of at least T+2')
        prompts = endpoint_prompts(T, plan)
        child_pos = [torch.tensor(row, device=device) for row in prompts[:-1]]
        # All examples follow the same position schedule, even after invalid
        # children or early EOS remove some of the batch. No teacher tokens.
        root_ids = prompts[-1] + tuple(range(T + 1, T + cap + 1))
        root_pos = torch.tensor(root_ids, device=device)
    # Device counters, transferred to host once at the end.
    totals = torch.zeros(5 if expected_length is None else 7, device=device, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, examples, batch_size):
            B = min(examples - start, batch_size)
            symbols = _symbols(n, T, B, device, gen, p)
            final = symbols.sum(1).remainder_(n).add_(n)
            if offsets is not None:
                row_ids = torch.arange(start, start+B, device=device)
            if children:
                # Run the same local frames as in training, but never compute
                # teacher returns. A wrong (valid) return propagates to its parent.
                tokens = symbols
                for i, frame in enumerate(plan[:-1]):
                    args = prompt(tokens, frame, n)
                    pred = model(args, position_ids=child_pos[i]) if anchored else model(args)
                    logits = getattr(pred, 'logits', pred)
                    answer = logits[:, -1].argmax(-1)
                    totals[3] += len(answer)
                    totals[4] += (answer == eos).sum()
                    keep = ((answer >= n) & (answer < eos)).nonzero(as_tuple=True)[0]
                    if keep.numel() == 0:
                        break
                    tokens = torch.cat((tokens, answer[:, None]), dim=1).index_select(0, keep)
                    final = final.index_select(0, keep)
                if keep.numel() == 0:
                    continue
                window = prompt(tokens, plan[-1], n)
            else:
                # Including the fully contracted recursive tree: ordinary dense decode.
                window = torch.cat((symbols, symbols.new_full((B, 1), n)), dim=1)
            for j in range(children, cap):
                if anchored:
                    # q0 is at T, the first generated token at T+1. If the
                    # root keeps generating, slide in *position* space: IDs
                    # can have gaps, so merely clipping token count is unsafe.
                    end = len(prompts[-1]) + j - children
                    offset = max(0, root_ids[end - 1] + 1 - ctx)
                    pos = root_pos[bisect_left(root_ids, offset):end]
                    window = window[:, -len(pos):]
                    pred = model(window, position_ids=pos - offset if offset else pos)
                else:
                    window = window[:, -ctx:]
                    pred = model(window)
                logits = getattr(pred, 'logits', pred)
                nxt = logits[:, -1].argmax(-1)
                del logits, pred
                done = nxt == eos
                pre_eos_ok = done & (window[:, -1] == final)
                if children and j == children:
                    # The local query token isn't a generated root answer.
                    pre_eos_ok = torch.zeros_like(done)
                totals[0] += pre_eos_ok.sum()
                if j == children + 1:
                    totals[1] += pre_eos_ok.sum()
                if j == children:
                    totals[2] += (nxt == final).sum()
                totals[3] += len(nxt)
                totals[4] += done.sum()
                if j+1 == expected_length:
                    totals[5] += done.sum()
                    totals[6] += pre_eos_ok.sum()
                # Select survivors only once, avoiding wasted model forwards on
                # finished rows. Every survivor is still at the same time step.
                keep = (~done).nonzero(as_tuple=True)[0]
                if offsets is not None:
                    valid = done & (window[:, -1] >= n) & (window[:, -1] < eos)
                    offsets[row_ids] = torch.where(valid, (window[:, -1] - final) % n, -1)
                    row_ids = row_ids.index_select(0, keep)
                if not len(keep):
                    break
                window = torch.cat((window, nxt[:, None]), dim=1).index_select(0, keep)
                final = final.index_select(0, keep)
    finally:
        model.train(was_training)
    keys = ('paper_acc', 'strict_acc', 'first_acc', 'mean_emitted_length', 'eos_rate')
    if expected_length is not None:
        keys += ('length_rate', 'length_and_final_acc')
    scores = {key: value / examples for key, value in zip(keys, totals.tolist())}
    if children:
        scores['root_first_acc'] = scores.pop('first_acc')
        scores['recursive_strict_acc'] = scores['strict_acc']
        scores['strict_acc'] = 0.0  # child calls mean this wasn't a direct answer
    return scores
