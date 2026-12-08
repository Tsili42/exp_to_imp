"""Run with python -m unittest discover -s looped -p test_fixed_distance.py."""
import itertools
import json
import math
import random
import unittest
from collections import Counter, defaultdict

import torch

if __package__:
    from .fixed_distance import Z_SCORES, _completion_counts, _condition, _unrank, fixed_distance_probe
else:
    from fixed_distance import Z_SCORES, _completion_counts, _condition, _unrank, fixed_distance_probe


class Oracle(torch.nn.Module):
    def __init__(self, n, T, k, constant=False):
        super().__init__()
        self.n, self.T, self.k = n, T, k
        self.prompts = []
        self.constant = constant

    def forward(self, x):
        n, T, k = self.n, self.T, self.k
        assert not torch.is_grad_enabled() and not self.training
        assert x.shape[1] == T + 1 and (x[:, T] == n).all()
        assert ((0 <= x[:, :T]) & (x[:, :T] < n)).all()
        self.prompts.extend(x.tolist())
        residue = x[:, :k].sum(-1) % n
        if self.constant:
            residue = torch.zeros_like(residue)
        logits = torch.zeros(len(x), T + 1, 2 * n + 1)
        logits[torch.arange(len(x)), -1, n + residue] = 1
        return logits


class FixedDistanceTest(unittest.TestCase):
    def test_exact_uniform_conditional_bijection(self):
        # Enumerate every equally probable rank, not a stochastic frequency test.
        for n in (2, 3, 4):
            k = 5
            ways = _completion_counts(n, k)
            for length in range(k + 1):
                ref = defaultdict(list)
                for digits in itertools.product(range(n), repeat=length):
                    ref[sum(digits)].append(digits)
                self.assertEqual(sum(ways[length]), n ** length)
                for s, strings in ref.items():
                    self.assertEqual(ways[length][s], len(strings))
                    got = [tuple(_unrank(n, ways[:length + 1], s, r)) for r in range(len(strings))]
                    self.assertEqual(got, strings)
        self.assertGreater(_completion_counts(5, 50)[50][100], 2**64)

    def test_support_and_rounding(self):
        for n in range(2, 8):
            for k in range(1, 13):
                m = k * (n - 1)
                sigma = math.sqrt(k * (n * n - 1) / 12)
                for z in Z_SCORES:
                    row = _condition(n, k, k, z)
                    t = m / 2 + z * sigma
                    if t < -1e-12 or t > m + 1e-12:
                        self.assertEqual(row['skip_reason'], 'target_outside_support')
                        self.assertEqual(row['sums_by_residue'], [])
                    else:
                        self.assertIsNone(row['skip_reason'])
                        self.assertEqual(len(row['sums_by_residue']), n)
                        for r, s in enumerate(row['sums_by_residue']):
                            feasible = range(r, m + 1, n)
                            self.assertIn(s, feasible)
                            self.assertAlmostEqual(abs(s - t), min(abs(a - t) for a in feasible))
                            self.assertAlmostEqual(row['realized_z_by_residue'][r], (s - m / 2) / sigma)
        self.assertEqual(_condition(2, 2, 2, 0)['sums_by_residue'], [0, 1])  # tie -> lower
        self.assertEqual(_condition(2, 4, 4, 2)['sums_by_residue'], [4, 3])  # exact endpoint
        self.assertEqual(_condition(3, 8, 1, 1)['sums_by_residue'], [0, 1, 2])

    def test_prompt_sampling_and_reproducibility(self):
        n, T, k, examples = 3, 5, 3, 601
        def run(seed, batch, constant=False):
            oracle = Oracle(n, T, k, constant).eval()
            result = fixed_distance_probe(oracle, n, T, k, 'cpu', examples, batch, seed)
            return result, oracle.prompts
        torch_state, py_state = torch.get_rng_state(), random.getstate()
        rows, prompts = run(170, 37)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(py_state, random.getstate())
        self.assertEqual((rows, prompts), run(170, 81))
        self.assertNotEqual(prompts, run(171, 37)[1])
        constant, paired = run(170, 60, constant=True)
        self.assertEqual(paired, prompts)
        self.assertEqual([row['z'] for row in rows], list(Z_SCORES))
        json.dumps(rows, allow_nan=False)
        for i, row in enumerate(rows):
            group = prompts[i * examples:(i + 1) * examples]
            self.assertEqual(len(group), examples)
            self.assertIsNone(row['skip_reason'])
            self.assertEqual((row['n_eval'], row['correct'], row['acc']), (examples, examples, 1.0))
            sums = [sum(p[:k]) for p in group]
            self.assertEqual(set(sums), set(row['sums_by_residue']))
            residue_counts = Counter(s % n for s in sums)
            self.assertEqual(row['n_by_residue'], [residue_counts[r] for r in range(n)])
            self.assertLessEqual(max(row['n_by_residue']) - min(row['n_by_residue']), 1)
            self.assertEqual(constant[i]['correct'], residue_counts[0])
            for r in range(n):
                suffixes = Counter(tuple(p[k:T]) for p, s in zip(group, sums) if s % n == r)
                # For each residue the two suffix positions independently span the alphabet.
                self.assertEqual(set(suffixes), set(itertools.product(range(n), repeat=T-k)))
        self.assertEqual(len(prompts), len(rows) * examples)

    def test_skipped_tails_never_call_model(self):
        oracle = Oracle(3, 1, 1).eval()
        rows = fixed_distance_probe(oracle, 3, 1, 1, 'cpu', 9, 4, 0)
        self.assertEqual([r['n_eval'] for r in rows], [0, 9, 9, 9, 0])
        self.assertEqual(len(oracle.prompts), 27)
        for row in (rows[0], rows[-1]):
            self.assertEqual(row['skip_reason'], 'target_outside_support')
            self.assertEqual(row['correct'], 0)
            self.assertIsNone(row['acc'])
            self.assertEqual(row['realized_z_by_residue'], [])
        for row in rows[1:-1]:
            self.assertEqual(row['n_by_residue'], [3, 3, 3])
            self.assertEqual(row['correct'], 9)


if __name__ == '__main__':
    unittest.main()
