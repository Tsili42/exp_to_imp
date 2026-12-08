"""Run with python -m unittest discover -s looped -p test_data.py."""

import unittest

import torch
from torch import nn

if __package__:
    from .data import batch, evaluate
else:
    from data import batch, evaluate


class TinyLM(nn.Module):
    """Script mixed-length greedy outputs derived solely from the input prompt."""

    def __init__(self, n, T, mode):
        super().__init__()
        self.n, self.T, self.mode = n, T, mode
        self.context = T + 3
        self.prompts = []

    def forward(self, tokens):
        assert not self.training and not torch.is_grad_enabled()
        B, L = tokens.shape
        n, T = self.n, self.T
        assert L <= self.context
        new_count = L - (T + 1)
        if new_count == 0:
            assert (tokens[:, T] == n).all()
            assert (tokens[:, :T] < n).all()
            self.prompts.append(tokens.clone())
        target = tokens[:, :T].sum(1) % n + n
        eos = torch.full_like(target, 2*n)
        if self.mode == 'never':
            answer = torch.full_like(target, n)
        elif self.mode == 'immediate':
            answer = eos
        elif self.mode == 'oracle':
            answer = target if new_count == 0 else eos
        elif new_count == 0:
            # Half the input types answer immediately; the others emit a
            # symbol (guaranteed incorrect first token) before the answer.
            answer = torch.where(tokens[:, 0] == 0, target, 0)
        elif new_count == 1:
            answer = torch.where(tokens[:, 0] == 0, eos, target)
        else:
            answer = eos
        scores = torch.zeros(B, 1, 2*n+1)
        scores[:, 0].scatter_(1, answer[:, None], 1.)
        return scores.expand(-1, L, -1)


class TestData(unittest.TestCase):
    def test_alignment_and_curricula(self):
        n, T, B = 5, 4, 12
        reference = None
        for stage in (1, 2, T):
            for curriculum, ix in [('left', list(range(stage-1, T))),
                                   ('right', [*range(T-stage), T-1]),
                                   ('cot', list(range(T))), ('none', [T-1])]:
                with self.subTest(stage=stage, curriculum=curriculum):
                    x, y, final = batch(n,T,B,stage,curriculum,'cpu',torch.Generator().manual_seed(12))
                    symbols = x[:, :T]
                    if reference is None:
                        reference = symbols.clone()
                    self.assertTrue(torch.equal(symbols, reference))
                    self.assertEqual(x.shape, (B, T+1+len(ix)))
                    self.assertTrue((x[:, T] == n).all())
                    expected = torch.tensor([[n + sum(row[:i+1]) % n for i in ix] for row in symbols.tolist()])
                    self.assertTrue(torch.equal(expected, x[:, T+1:]))
                    self.assertTrue(torch.equal(expected, y[:, T:-1]))
                    self.assertTrue((y[:, :T] == -1).all())
                    self.assertTrue((y[:, -1] == 2*n).all())
                    self.assertTrue(torch.equal(expected[:, -1], final))

    def test_inductive_targets_every_stride_without_forcing_qT(self):
        T = 25
        for n in (3, 5):
            for k in range(1, T+1):
                x, y, final = batch(n, T, 16, k, 'inductive', 'cpu', torch.Generator().manual_seed(42))
                prefix = x[:, :T].cumsum(1).remainder(n) + n
                expected = torch.stack([prefix[:, t-1] for t in range(1, T+1) if t % k == 0], dim=1)
                self.assertEqual(x.shape[1], T+1+T//k)
                self.assertTrue(torch.equal(x[:, T+1:], expected))
                self.assertTrue(torch.equal(y[:, T:-1], expected))
                self.assertTrue((x[:, T] == n).all() and (y[:, :T] == -1).all())
                self.assertTrue((y[:, -1] == 2*n).all())
                self.assertTrue(torch.equal(final, prefix[:, -1]))

    def test_fresh_and_binomial(self):
        g = torch.Generator().manual_seed(31)
        n, T = 4, 6
        def draw(p):
            return batch(n,T,4000,1,'none','cpu',g,p)[0][:, :T]
        self.assertTrue((draw(0) == 0).all())
        self.assertTrue((draw(1) == n-1).all())
        x = draw(None)
        self.assertFalse(torch.equal(x, draw(None)))
        def pmf(x):
            return x.flatten().bincount(minlength=n) / x.numel()
        self.assertTrue(torch.allclose(pmf(x), torch.full((4,), .25), atol=.02))
        x = draw(.25)
        self.assertTrue(torch.allclose(pmf(x), torch.tensor([27,27,9,1]) / 64, atol=.02))
        # Also check adjacent symbols are not repetitions of a shared draw.
        joint_zero = ((x[:, 1:] == 0) & (x[:, :-1] == 0)).float().mean().item()
        self.assertAlmostEqual(joint_zero, (27/64)**2, delta=.02)

    def test_oracle_no_teacher_states_and_rng_isolation(self):
        model = TinyLM(5, 3, 'oracle')
        before = torch.get_rng_state()
        expected = dict(paper_acc=1., strict_acc=1., first_acc=1., mean_emitted_length=2., eos_rate=1.)
        for curriculum, stage in [('none', 1), ('left', 2), ('right', 3), ('cot', 2)]:
            self.assertEqual(evaluate(model,5,3,stage,curriculum,'cpu',101,11,4), expected)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(model.training)
        prompts = [torch.cat(model.prompts[i:i+3]) for i in range(0, 12, 3)]
        self.assertTrue(all(torch.equal(prompts[0], prompt) for prompt in prompts))

    def test_variable_length_decoding(self):
        model = TinyLM(2, 3, 'mixed')
        m = evaluate(model,2,3,1,'cot','cpu',17,77,16)
        num_direct = (torch.cat(model.prompts)[:, 0] == 0).sum().item()
        self.assertTrue(0 < num_direct < 77)
        self.assertEqual(m, dict(paper_acc=1., strict_acc=num_direct/77,
                                 first_acc=num_direct/77, mean_emitted_length=(3*77-num_direct)/77, eos_rate=1.))

    def test_immediate_eos_and_no_eos_at_cap(self):
        # All-zero OOD makes q_T == q_0 exactly. Replicate upstream's immediate-EOS edge case.
        m = evaluate(TinyLM(3,2,'immediate'),3,2,1,'cot','cpu',9,7,4,p=0)
        self.assertEqual(m, dict(paper_acc=1., strict_acc=0., first_acc=0., mean_emitted_length=1., eos_rate=1.))
        m = evaluate(TinyLM(3,2,'never'),3,2,2,'none','cpu',9,7,4,p=0)
        self.assertEqual(m, dict(paper_acc=0., strict_acc=0., first_acc=1., mean_emitted_length=21., eos_rate=0.))


if __name__ == '__main__':
    unittest.main()
