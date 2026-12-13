import math
import unittest
from unittest.mock import patch

import torch

from looped.model import Decoder, pooled_attention_stats


class AttentionEntropyTests(unittest.TestCase):
    def test_causal_uniform_and_diagonal(self):
        q = torch.zeros(3, 5, 7, 4, dtype=torch.double, requires_grad=True)
        stats = pooled_attention_stats(q, q, .5)
        lengths = torch.arange(1, 8, dtype=torch.double)
        torch.testing.assert_close(stats[0], lengths.log())
        torch.testing.assert_close(stats[1], lengths.reciprocal())
        stats[0].mean().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_average_over_heads_not_over_examples_or_entropies(self):
        # Last row: two individually deterministic heads at different keys.
        q = torch.ones(1, 2, 2, 1, dtype=torch.double, requires_grad=True)
        k = torch.tensor([[[[1000.], [-1000.]], [[-1000.], [1000.]]]], dtype=torch.double)
        stats = pooled_attention_stats(q, k, 1.)
        self.assertAlmostEqual(stats[0, 1].item(), math.log(2))
        self.assertAlmostEqual(stats[1, 1].item(), .5)
        # The same heads as two separate examples, one head each, must give zero.
        batch = pooled_attention_stats(q.transpose(0,1), k.transpose(0,1), 1.)
        self.assertEqual(batch[0, 1].item(), 0.)
        stats[0].mean().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_gradient_against_unpadded_row_reference(self):
        torch.manual_seed(27)
        q, k = (torch.randn(2, 3, 5, 4, dtype=torch.double, requires_grad=True) for _ in range(2))
        entropy = pooled_attention_stats(q, k, .5)[0].mean()
        ref = []
        for i in range(5):
            scores = (q[:, :, i:i+1] * k[:, :, :i+1]).sum(-1) / 2
            probs = torch.stack([h.softmax(-1) for h in scores.unbind(1)]).mean(0)
            ref.append(torch.distributions.Categorical(probs=probs).entropy())
        target = torch.stack(ref).mean()
        torch.testing.assert_close(entropy, target)
        grads = torch.autograd.grad(entropy, (q, k))
        torch.testing.assert_close(grads, torch.autograd.grad(target, (q, k)))
        self.assertTrue(all(g.abs().sum() > 0 for g in grads))

    def test_does_not_change_dropout_path_or_require_inference_statistics(self):
        torch.manual_seed(31)
        m = Decoder(11, 20, 24, 6, 32, loops=4, tied=False, dropout=.25).train()
        ids = torch.randint(11, (2, 8))
        state = torch.get_rng_state()
        with patch('looped.model.pooled_attention_stats', side_effect=AssertionError('unexpected recompute')):
            normal = m(ids)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(state)
        layers = []
        actual = m(ids, attention_stats=layers)
        torch.testing.assert_close(normal, actual, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertEqual(len(layers), 4)
        entropy = torch.stack(layers)[:, 0].mean()
        entropy.backward()
        for b in m.blocks:
            dq, dk, _ = b.attn.qkv.weight.grad.chunk(3)
            for g in (dq, dk):
                self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
        # The last layer's attention penalty depends on Q and K, not its values or the final norm.
        self.assertEqual(m.blocks[-1].attn.qkv.weight.grad.chunk(3)[2].abs().sum().item(), 0.)
        self.assertIsNone(m.ln_f.weight.grad)
        m.eval()
        with torch.no_grad(), patch('looped.model.pooled_attention_stats', side_effect=AssertionError('inference')):
            m(ids)

    def test_tied_penalty_and_gradients_match_explicit_unroll(self):
        # Each application has its own attention distribution. Compare the
        # mean penalty and the accumulated shared gradient to copied layers.
        torch.manual_seed(401)
        ids = torch.randint(7, (2, 6))
        for depth in (4, 10, 25):
            cfg = dict(vocab=7, context=7, width=12, heads=3, mlp=20, loops=depth, dropout=0.)
            tied = Decoder(**cfg, tied=True).double()
            flat = Decoder(**cfg, tied=False).double()
            flat.wte.load_state_dict(tied.wte.state_dict())
            flat.wpe.load_state_dict(tied.wpe.state_dict())
            for layer in flat.blocks:
                layer.load_state_dict(tied.blocks[0].state_dict())
            stats, refs = [], []
            tied(ids, attention_stats=stats)
            flat(ids, attention_stats=refs)
            self.assertEqual(len(stats), depth)
            self.assertEqual(len(tied.blocks), 1)
            torch.testing.assert_close(torch.stack(stats), torch.stack(refs))
            penalty = torch.stack(stats)[:, 0].mean()
            reference = sum(s[0].mean() for s in refs) / depth
            torch.testing.assert_close(penalty, reference)
            penalty.backward()
            reference.backward()
            grad = tied.blocks[0].attn.qkv.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            torch.testing.assert_close(grad, sum(b.attn.qkv.weight.grad for b in flat.blocks),
                                       atol=1e-11, rtol=1e-9)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_padded_bf16_distribution_uses_original_scale(self):
        torch.manual_seed(21)
        q, k = (torch.randn(2, 4, 13, 4, dtype=torch.bfloat16, device='cuda', requires_grad=True) for _ in range(2))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            stats = pooled_attention_stats(torch.nn.functional.pad(q, (0,4)), torch.nn.functional.pad(k, (0,4)), .5)
        self.assertEqual(stats.dtype, torch.float32)
        expected = pooled_attention_stats(q.detach().float().cpu(), k.detach().float().cpu(), .5)
        torch.testing.assert_close(stats.cpu(), expected, rtol=2e-5, atol=2e-6)
        stats[0].mean().backward()
        for a in [q, k]:
            self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0)


if __name__ == '__main__':
    unittest.main()
