import unittest

import torch
from looped.loop_schedule import progressive_passes
from looped.model import Decoder


class ProgressiveDepthTests(unittest.TestCase):
    def test_schedule(self):
        def ds(t, cap=4):
            return [progressive_passes(k, t, cap) for k in range(1, t+1)]
        self.assertEqual(ds(15), [1]*2 + [2]*2 + [3]*4 + [4]*7)
        self.assertEqual(ds(25), [1]*2 + [2]*2 + [3]*3 + [4]*18)
        self.assertEqual(ds(25, 5), [1]*2 + [2]*2 + [3]*3 + [4]*6 + [5]*12)
        self.assertEqual(ds(1), [1])
        self.assertEqual(ds(25, 1), [1]*25)
        for args in [(0, 15, 4), (26, 25, 4), (1, 25, 0)]:
            with self.assertRaises(ValueError):
                progressive_passes(*args)

    def test_executes_same_block_exactly_k_times(self):
        torch.manual_seed(16)
        m = Decoder(7, 8, 12, 3, 20, 4, tied=True, dropout=0.).eval()
        ids = torch.tensor([[1, 2, 2, 0, 3]])
        baseline = m(ids).detach()
        params = [id(p) for p in m.parameters()]
        for k in [1, 2, 3, 4]:
            calls = []
            hook = m.blocks[0].register_forward_hook(lambda mod, inp, out: calls.append(mod))
            m.set_active_loops(k)
            y = m(ids)
            hook.remove()
            self.assertEqual(calls, [m.blocks[0]]*k)
            self.assertEqual(params, [id(p) for p in m.parameters()])
            x = m.wte(ids) + m.wpe(torch.arange(ids.size(1)))
            for _ in range(k):
                x = m.blocks[0](x)
            torch.testing.assert_close(y, m.lm_head(m.ln_f(x)), atol=0, rtol=0)
        torch.testing.assert_close(y, baseline, atol=0, rtol=0)
        for k in [0, 5]:
            with self.assertRaises(ValueError):
                m.set_active_loops(k)
