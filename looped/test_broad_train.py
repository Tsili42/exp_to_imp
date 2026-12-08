"""Run with python -m unittest discover -s looped -p test_broad_train.py."""

import unittest

import torch

if __package__:
    from .data import batch
else:
    from data import batch


def gen(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


class TestBroadTrain(unittest.TestCase):
    def test_sequence_mixture_and_base_alignment(self):
        n, T, B = 5, 128, 4096
        args = (n, T, B, 1, 'none', 'cpu')
        base, control, aux = gen(73), gen(73), gen(100)
        x = batch(*args, base, mixture_generator=aux)[0][:, :T]
        original = torch.randint(n, (B, T), generator=control)
        self.assertTrue(torch.equal(base.get_state(), control.get_state()))
        # At T=128 an independently resampled row essentially never equals
        # the original row. Thus we can measure fractions from outputs alone.
        kept = (x == original).all(1)
        self.assertAlmostEqual(kept.float().mean().item(), .8, delta=.025)
        changed = x[~kept].float()
        # Classify by first half only; measure the held-out symbols. If p
        # were chosen anew per token, both groups would instead average 2.
        low = changed[:, :T//2].mean(1) < (n-1)/2
        for mask, p in ((low, .35), (~low, .65)):
            self.assertAlmostEqual(mask.sum().item()/B, .1, delta=.02)
            held_out = changed[mask, T//2:]
            self.assertAlmostEqual(held_out.mean().item(), (n-1)*p, delta=.035)
            self.assertAlmostEqual(held_out.var().item(), (n-1)*p*(1-p), delta=.045)
            # IID draws also give the expected variance of a half-row mean.
            self.assertAlmostEqual(held_out.mean(1).var().item(),
                                   (n-1)*p*(1-p)/(T//2), delta=.005)

    def test_replaced_targets_all_curricula(self):
        n, T, k = 5, 11, 3
        traces = {'left': list(range(k, T+1)), 'right': [*range(1, T-k+1), T],
                  'inductive': list(range(k, T+1, k)), 'cot': list(range(1, T+1)),
                  'none': [T]}
        for curriculum, indices in traces.items():
            with self.subTest(curriculum=curriculum):
                x, y, final = batch(n, T, 256, k, curriculum, 'cpu', gen(12),
                                    mixture_generator=gen(40))
                symbols = x[:, :T]
                self.assertTrue(((symbols >= 0) & (symbols < n)).all().item())
                trace = torch.stack([n + symbols[:, :i].sum(1) % n for i in indices], dim=1)
                self.assertTrue(torch.equal(final, n + symbols.sum(1) % n))
                self.assertTrue((x[:, T] == n).all().item())
                self.assertTrue(torch.equal(x[:, T+1:], trace))
                self.assertTrue(torch.equal(y[:, T:-1], trace))
                self.assertTrue((y[:, :T] == -1).all().item())
                self.assertTrue((y[:, -1] == 2*n).all().item())

    def test_resume_and_no_global_rng_use(self):
        state = torch.get_rng_state()
        args = (5, 17, 96, 4, 'left', 'cpu')
        base, aux = gen(1), gen(2)
        batch(*args, base, mixture_generator=aux)
        saved = (base.get_state(), aux.get_state())
        expected = batch(*args, base, mixture_generator=aux)
        resumed_base, resumed_aux = gen(7), gen(8)
        resumed_base.set_state(saved[0])
        resumed_aux.set_state(saved[1])
        actual = batch(*args, resumed_base, mixture_generator=resumed_aux)
        for want, got in zip(expected, actual):
            self.assertTrue(torch.equal(want, got))
        self.assertTrue(torch.equal(base.get_state(), resumed_base.get_state()))
        self.assertTrue(torch.equal(aux.get_state(), resumed_aux.get_state()))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_legacy_streams_and_incompatible_arguments(self):
        args = (3, 9, 64, 1, 'cot', 'cpu')
        for p in (None, .2, .8):
            base, ref = gen(17), gen(17)
            x = batch(*args, base, p, mixture_generator=None)[0]
            symbols = (torch.randint(3, (64, 9), generator=ref) if p is None else
                       (torch.rand(64, 9, 2, generator=ref) < p).sum(-1))
            self.assertTrue(torch.equal(x[:, :9], symbols))
            self.assertTrue(torch.equal(base.get_state(), ref.get_state()))
        with self.assertRaises(ValueError):
            batch(*args, gen(1), .4, mixture_generator=gen(2))
        with self.assertRaises(ValueError):
            g = gen(1)
            batch(*args, g, mixture_generator=g)


if __name__ == '__main__':
    unittest.main()
