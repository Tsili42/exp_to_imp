"""First-token probe invariants; run with python -m unittest looped.test_region_probe."""
import json
import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn

if __package__:
    from .region_probe import region_probe, drift_probe
else:
    from region_probe import region_probe, drift_probe


class Spy(nn.Module):
    def __init__(self, n, T, k, oracle=True):
        super().__init__()
        self.n, self.T, self.k, self.oracle = n, T, k, oracle
        self.symbols = []

    def forward(self, prompt):
        n, T, k = self.n, self.T, self.k
        assert not self.training and not torch.is_grad_enabled()
        assert prompt.size(1) == T+1 and (prompt[:, -1] == n).all()
        x = prompt[:, :-1]
        assert ((x >= 0) & (x < n)).all()
        self.symbols.append(x.clone())
        ok = x[:, :k].sum(1) % n + n
        # The non-oracle deliberately reads the *last symbol*, not q_0.
        pred = ok if self.oracle else n + x[:, -1]
        scores = torch.zeros((len(x), T+1, 2*n+1), device=x.device)
        scores[:, -1].scatter_(1, pred[:, None], 1.)
        return SimpleNamespace(logits=scores)


class RegionProbeTest(unittest.TestCase):
    def test_paired_splices_and_counts(self):
        n, T, k, N = 5, 5, 2, 257
        net = Spy(n, T, k, oracle=False)
        rows = region_probe(net, n, T, k, 'cpu', N, 128, 909)
        json.dumps(rows, allow_nan=False)
        self.assertTrue(net.training)
        self.assertEqual(len(net.symbols), 3*7)  # one final short batch
        cols = [torch.cat(net.symbols[i::7]) for i in range(7)]
        u = cols[0]
        ur = rows[0]
        self.assertEqual((ur['p'], ur['region']), (None, 'uniform'))
        ref_ok = u[:, -1] == u[:, :k].sum(1) % n
        self.assertEqual(ur['correct'], int(ref_ok.sum()))
        for i, p in [(1, .2), (4, .8)]:
            prefix, suffix, both = cols[i:i+3]
            self.assertTrue(torch.equal(prefix, torch.cat((both[:, :k], u[:, k:]), 1)))
            self.assertTrue(torch.equal(suffix, torch.cat((u[:, :k], both[:, k:]), 1)))
            for row, name, v in zip(rows[i:i+3], ('prefix_only','suffix_only','both'), (prefix,suffix,both)):
                ok = v[:, -1] == v[:, :k].sum(1) % n
                flips = int((u[:, -1] != v[:, -1]).sum())
                self.assertEqual((row['p'], row['region'], row['k'], row['n_eval']), (p, name, k, N))
                self.assertIsNone(row['identical_to'])
                self.assertEqual((row['correct'], row['acc']), (int(ok.sum()), int(ok.sum())/N))
                self.assertEqual((row['pred_flips'], row['pred_flip_rate']), (flips, flips/N))
                self.assertEqual(row['correct_to_wrong'], int((ref_ok & ~ok).sum()))
                self.assertEqual(row['wrong_to_correct'], int((~ref_ok & ok).sum()))
                self.assertEqual(row['mean_raw_prefix_sum'], int(v[:, :k].sum())/N)
            self.assertEqual(rows[i]['pred_flips'], 0)
            self.assertGreater(rows[i+1]['pred_flips'], 0)
            self.assertGreater(rows[i+1]['correct_to_wrong'], 0)
            self.assertGreater(rows[i+1]['wrong_to_correct'], 0)

    def test_modular_oracle_rng_and_endpoint(self):
        before = torch.get_rng_state()
        for k in (2, 5):
            net = Spy(3, 5, k).eval()
            rows = region_probe(net, 3, 5, k, 'cpu', 33, 17, 609)
            repeat = Spy(3, 5, k)
            self.assertEqual(rows, region_probe(repeat, 3, 5, k, 'cpu', 33, 17, 609))
            self.assertFalse(net.training)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(net.symbols, repeat.symbols)))
            self.assertTrue(all(r['correct'] == 33 and r['acc'] == 1. for r in rows))
            self.assertTrue(all(r['pred_flips'] == 0 for r in rows if r['region'] in ('uniform', 'suffix_only')))
            if k == 5:
                metrics = lambda r: {key: v for key, v in r.items() if key not in ('region','p','identical_to')}
                for i in (1, 4):
                    self.assertEqual(rows[i+1]['identical_to'], 'uniform')
                    self.assertEqual(metrics(rows[i+1]), metrics(rows[0]))
                    self.assertEqual(rows[i+2]['identical_to'], 'prefix_only')
                    self.assertEqual(metrics(rows[i+2]), metrics(rows[i]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_drift_calibration_and_uniform_suffix(self):
        before = torch.get_rng_state()
        n, T, k, N = 5, 11, 8, 1025
        net = Spy(n, T, k)
        rows = drift_probe(net, n, T, k, 'cpu', N, 256, 602)
        self.assertTrue(net.training)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        cols = [torch.cat(net.symbols[i::4]) for i in range(4)]
        json.dumps(rows, allow_nan=False)
        self.assertEqual([r['z'] for r in rows], [-2,-1,1,2])
        for row, x in zip(rows, cols):
            self.assertFalse(row['skipped'])
            self.assertEqual((row['n_eval'],row['correct'],row['acc']), (N,N,1.))
            target_mean = k*(n-1)/2 + row['z']*math.sqrt(k*(n*n-1)/12)
            self.assertAlmostEqual(k*(n-1)*row['p_k'], target_mean)
            self.assertEqual(row['mean_raw_prefix_sum'], int(x[:, :k].sum())/N)
            self.assertAlmostEqual(row['mean_raw_prefix_sum'], target_mean, delta=.45)
            self.assertTrue(torch.equal(x[:, k:], cols[0][:, k:]))
        freq = cols[0][:, k:].flatten().bincount(minlength=n) / (N*(T-k))
        self.assertTrue(torch.allclose(freq, torch.full((n,), 1/n), atol=.04))

    def test_drift_unattainable_and_boundary(self):
        net = Spy(2, 1, 1)
        rows = drift_probe(net, 2, 1, 1, 'cpu', 7, 3, 7)
        for row in (rows[0], rows[-1]):
            self.assertTrue(row['skipped'])
            self.assertEqual((row['n_eval'],row['correct'],row['acc']), (0,0,None))
            self.assertIsNone(row['mean_raw_prefix_sum'])
        for row, pk in zip(rows[1:3], (0.,1.)):
            self.assertFalse(row['skipped'])
            self.assertEqual((row['p_k'],row['mean_raw_prefix_sum'],row['correct']), (pk,pk,7))


if __name__ == '__main__':
    unittest.main()
