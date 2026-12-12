"""Transport the learned absolute embeddings of retained state tokens, not their prediction queries."""
import torch


@torch.no_grad()
def transfer_retained_(weight, T, new_stage, curriculum):
    """Advance by one unpadded removal, returning the inclusive destination row range.

    Symbols occupy rows 0..T-1 and q0 occupies row T in every stage. The final
    state qT is an *input* to the EOS prediction, not the query predicting qT.
    Call once, on entry to new_stage, before training that stage. The optimizer
    is reset separately at every boundary by the standard training protocol.
    """
    if curriculum not in ('left', 'right') or not 2 <= new_stage <= T:
        raise ValueError('Expected a single transition into stage 2..T of left/right removal')
    if weight.ndim != 2 or weight.shape[0] < 2*T+1:
        raise ValueError('Position table too short for the full trace')
    last = 2*T - new_stage + 1  # new row of qT; the old qT row was last+1
    first = T + 1 if curriculum == 'left' else last
    # Left: q_new_stage,...,qT all move one slot. Right: only qT moves.
    # The ranges overlap on the left; all copies must read the pre-switch table.
    weight[first:last+1].copy_(weight[first+1:last+2].clone())
    return first, last
