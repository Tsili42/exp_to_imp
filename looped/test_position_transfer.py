"""Retained *input* positions, including the causal distinction between qT and EOS."""
import unittest

import torch
from looped.data import batch, evaluate
from looped.model import Decoder
from looped.position_transfer import transfer_retained_


class PositionTransferTests(unittest.TestCase):
    def test_transport_matches_retained_trace_at_every_boundary(self):
        for T in (2, 15, 25):
            for side in ('left', 'right'):
                # Original table rows identify absolute positions. Repeated state
                # values cannot be used to determine which token to move.
                pos = torch.nn.Parameter(torch.arange(2*T+1, dtype=torch.float32)[:, None])
                for k in range(2, T+1):
                    first, last = transfer_retained_(pos, T, k, side)
                    retained = list(range(k, T+1)) if side == 'left' else list(range(1, T-k+1)) + [T]
                    expected = list(range(T+1)) + [T+i for i in retained]
                    self.assertEqual(pos[:len(expected), 0].tolist(), expected)
                    self.assertEqual((first, last), (T+1 if side=='left' else len(expected)-1, len(expected)-1))
                self.assertEqual(pos[T+1, 0].item(), 2*T)

    def test_simultaneous_copy_of_current_weights_and_untouched_rows(self):
        for side in ('left', 'right'):
            for k in range(2, 6):
                w = torch.nn.Parameter(torch.randn(11, 13))
                old = w.detach().clone()
                transfer_retained_(w, 5, k, side)
                # Explicitly delete q_(k-1) from the old left trace, or
                # delete the penultimate state from the old right trace.
                old_len = 5+1+(5-(k-1)+1)
                removed = 6 if side == 'left' else old_len-2
                indices = list(range(old_len)); indices.pop(removed)
                new_len = len(indices)
                torch.testing.assert_close(w[:new_len], old[indices], rtol=0, atol=0)
                torch.testing.assert_close(w[new_len:], old[new_len:], rtol=0, atol=0)
                self.assertTrue(w.is_leaf and w.requires_grad)
        for args in [(5, 1, 'left'), (5, 6, 'right'), (5, 3, 'inductive'), (7, 3, 'left')]:
            with self.assertRaises(ValueError):
                transfer_retained_(w, *args)

    def test_logits_match_fixed_logical_positions_and_protect_q0(self):
        for side in ('left', 'right'):
            torch.manual_seed(793)
            n, T = 5, 5
            m = Decoder(2*n+1, 2*T+1, width=12, heads=3, mlp=19, loops=4, tied=False, dropout=0).eval()
            initial = m.wpe.weight.detach().clone()
            for k in range(2, T+1):
                ids, _, _ = batch(n, T, 7, k, side, 'cpu', torch.Generator().manual_seed(622))
                with torch.no_grad():
                    before = m(ids)
                    transfer_retained_(m.wpe.weight, T, k, side)
                    after = m(ids)
                    untouched = T+1 if side=='left' else ids.size(1)-1
                    torch.testing.assert_close(after[:,:untouched], before[:,:untouched], atol=0, rtol=0)
                    self.assertFalse(torch.equal(after[:, -1], before[:, -1]))
                    orig = list(range(2*T+1))
                    if side == 'left':
                        del orig[T+1:T+k]
                    else:
                        del orig[-k:-1]
                    h = m.wte(ids) + initial[orig]
                    for block in m.blocks:
                        h = block(h)
                    torch.testing.assert_close(after, m.lm_head(m.ln_f(h)), rtol=0, atol=0)

    def test_observe_length_without_forcing_decoding(self):
        class FixedTrace(torch.nn.Module):
            def forward(self, ids):
                # All symbols are 0, qT=3. Emit qT, qT, EOS whatever the stage.
                score = torch.zeros(*ids.shape, 7)
                score[..., 3 if ids.size(1) < 6 else 6] = 1
                return score
        for expected in (2,3):
            scores = evaluate(FixedTrace(), 3, 3, 2, 'right', 'cpu', 91, 8, 4, p=0,
                              expected_length=expected)
            self.assertEqual(scores['paper_acc'], 1.)
            self.assertEqual(scores['strict_acc'], 0.)
            self.assertEqual(scores['length_rate'], float(expected==3))
            self.assertEqual(scores['length_and_final_acc'], float(expected==3))
