import unittest

import torch

if __package__:
    from .model import Decoder
else:  # Direct script or unittest discover -s src/looped
    from model import Decoder


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(317)
        self.cfg = dict(vocab=19, context=8, width=12, heads=3, mlp=17, loops=4,
                        dropout=0.0)
        self.ids = torch.tensor([[2, 3, 5, 7, 11], [1, 4, 9, 16, 6]])

    def test_sharing_and_param_counts(self):
        c = self.cfg
        w, m = c['width'], c['mlp']
        per_block = 4*w*w + 2*w*m + 9*w + m
        other = (c['vocab'] + c['context']) * w + 2*w
        for tied in (True, False):
            with self.subTest(tied=tied):
                net = Decoder(**c, tied=tied)
                self.assertIs(net.wte.weight, net.lm_head.weight)
                n = 1 if tied else c['loops']
                self.assertEqual(len(net.blocks), n)
                self.assertEqual(sum(p.numel() for p in net.parameters()),
                                 other + n*per_block)
                calls = []
                def record_call(module, args, output):
                    calls.append(module)
                handles = [mod.register_forward_hook(record_call)
                           for mod in [net.wte, net.wpe, *net.blocks]]
                try:
                    logits = net(self.ids)
                finally:
                    for h in handles:
                        h.remove()
                self.assertEqual(tuple(logits.shape), (*self.ids.shape, c['vocab']))
                self.assertEqual(calls, [net.wte, net.wpe] +
                                 [net.blocks[0 if tied else i] for i in range(c['loops'])])

    def test_one_block_more_passes_no_more_parameters(self):
        counts = []
        for depth in (4, 10, 25):
            net = Decoder(**dict(self.cfg, loops=depth)).eval()
            calls = []
            handle = net.blocks[0].register_forward_hook(lambda m, args, output: calls.append(m))
            try:
                logits = net(self.ids)
                logits.square().mean().backward()
            finally:
                handle.remove()
            self.assertEqual(len(net.blocks), 1)
            self.assertEqual(calls, [net.blocks[0]] * depth)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.blocks[0].parameters()))
            counts.append(sum(p.numel() for p in net.parameters()))
        self.assertEqual(len(set(counts)), 1)

    def test_copied_unrolled_forward_and_backward(self):
        a = Decoder(**self.cfg, tied=True).double()
        b = Decoder(**self.cfg, tied=False).double()
        for name in ('wte', 'wpe', 'ln_f'):
            getattr(b, name).load_state_dict(getattr(a, name).state_dict())
        for block in b.blocks:
            block.load_state_dict(a.blocks[0].state_dict())
        ya, yb = a(self.ids), b(self.ids)
        torch.testing.assert_close(ya, yb, atol=1e-12, rtol=1e-10)
        upstream = torch.randn_like(ya)
        ya.backward(upstream)
        yb.backward(upstream)
        bp = dict(b.named_parameters())
        for name, p in a.named_parameters():
            if name.startswith('blocks.0.'):
                suffix = name[len('blocks.0.'):]
                expected = sum(bp[f'blocks.{i}.{suffix}'].grad for i in range(b.loops))
            else:
                expected = bp[name].grad
            torch.testing.assert_close(p.grad, expected, atol=1e-12, rtol=1e-10)

    def test_two_layer_stack_four_loops(self):
        tied = Decoder(**self.cfg, tied=True, layers_per_loop=2).double()
        flat = Decoder(**dict(self.cfg, loops=8), tied=False).double()
        self.assertEqual((len(tied.blocks), tied.unrolled_depth), (2, 8))
        pa = set(map(id,tied.blocks[0].parameters()))
        self.assertTrue(pa.isdisjoint(map(id,tied.blocks[1].parameters())))
        for name in ('wte', 'wpe', 'ln_f'):
            getattr(flat, name).load_state_dict(getattr(tied, name).state_dict())
        for i, block in enumerate(flat.blocks):
            block.load_state_dict(tied.blocks[i % 2].state_dict())
        calls = []
        handles = [b.register_forward_hook(lambda m, args, out: calls.append(m)) for b in tied.blocks]
        try:
            y = tied(self.ids)
        finally:
            for handle in handles: handle.remove()
        self.assertEqual(calls, list(tied.blocks) * 4)
        z = flat(self.ids)
        torch.testing.assert_close(y, z)
        grad = torch.randn_like(y); y.backward(grad); z.backward(grad)
        for i, block in enumerate(tied.blocks):
            for name, p in block.named_parameters():
                expected = sum(dict(flat.blocks[j].named_parameters())[name].grad for j in range(i, 8, 2))
                torch.testing.assert_close(p.grad, expected, rtol=1e-10, atol=1e-12)

    def test_future_tokens_do_not_change_prefix(self):
        net = Decoder(**self.cfg).eval()
        changed = self.ids.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % self.cfg['vocab']
        with torch.no_grad():
            y0, y1 = net(self.ids), net(changed)
        torch.testing.assert_close(y0[:, :3], y1[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(y0[:, 3:], y1[:, 3:]))

    def test_input_injection(self):
        torch.manual_seed(5); plain = Decoder(**self.cfg).double().eval()
        torch.manual_seed(5); inj = Decoder(**self.cfg, input_injection='scalar').double().eval()
        # Same seed gives the same weights; alpha is the single extra parameter and starts at zero.
        self.assertEqual(sum(p.numel() for p in inj.parameters()), sum(p.numel() for p in plain.parameters()) + 1)
        self.assertEqual(inj.inject_alpha.item(), 0.0)
        with torch.no_grad():
            torch.testing.assert_close(inj(self.ids), plain(self.ids), rtol=0, atol=0)
        # alpha receives gradient at zero, so it can learn to turn injection on.
        inj.train(); inj(self.ids).logsumexp(-1).sum().backward()
        self.assertNotEqual(inj.inject_alpha.grad.item(), 0.0)
        # Nonzero alpha adds alpha*x0 before passes 2..L (not before pass 1), still causally.
        with torch.no_grad():
            inj.inject_alpha.fill_(0.7); inj.eval()
            pos = torch.arange(self.ids.size(1))
            x0 = inj.wte(self.ids) + inj.wpe(pos); x = x0
            for i in range(inj.unrolled_depth):
                x = inj.blocks[0](x if i == 0 else x + 0.7 * x0)
            torch.testing.assert_close(inj(self.ids), inj.lm_head(inj.ln_f(x)))
            self.assertFalse(torch.equal(inj(self.ids), plain(self.ids)))
        with self.assertRaises(ValueError):
            Decoder(**self.cfg, input_injection='vector')

    def test_loop_norm(self):
        torch.manual_seed(9); plain = Decoder(**self.cfg).double().eval()
        torch.manual_seed(9); net = Decoder(**self.cfg, loop_norm='rms').double().eval()
        w = self.cfg['width']
        self.assertEqual(sum(p.numel() for p in net.parameters()), sum(p.numel() for p in plain.parameters()) + w)
        with torch.no_grad():
            net.loop_norm.weight.copy_(torch.linspace(0.5, 1.5, w, dtype=torch.double))
            # Reference: shared RMSNorm after passes 1..L-1, none after the last; ln_f/readout unchanged.
            pos = torch.arange(self.ids.size(1))
            x = net.wte(self.ids) + net.wpe(pos)
            for i in range(net.unrolled_depth):
                x = net.blocks[0](x)
                if i < net.unrolled_depth - 1:
                    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * net.loop_norm.weight
            torch.testing.assert_close(net(self.ids), net.lm_head(net.ln_f(x)))
            self.assertFalse(torch.allclose(net(self.ids), plain(self.ids)))
            changed = self.ids.clone(); changed[:, 3:] = (changed[:, 3:] + 1) % self.cfg['vocab']
            torch.testing.assert_close(net(self.ids)[:, :3], net(changed)[:, :3], rtol=0, atol=0)
        # Two layers per loop: norm only between loop groups (after B, never between A and B).
        torch.manual_seed(9); two = Decoder(**self.cfg, layers_per_loop=2, loop_norm='rms').double().eval()
        calls = []
        two.loop_norm.register_forward_hook(lambda m, i, o: calls.append(1))
        with torch.no_grad():
            two(self.ids)
        self.assertEqual(len(calls), self.cfg['loops'] - 1)
        with self.assertRaises(ValueError):
            Decoder(**self.cfg, loop_norm='layer')

    def test_mixture_of_experts(self):
        c = self.cfg; w, m = c['width'], c['mlp']
        dense_mlp = w*m + m + m*w + w
        torch.manual_seed(3); dense = Decoder(**c)
        for e in (2, 4, 16):
            with self.subTest(experts=e):
                torch.manual_seed(3); net = Decoder(**c, experts=e).double()
                total = sum(p.numel() for p in net.parameters())
                base = sum(p.numel() for p in dense.parameters())
                # Total grows by (E-1) MLPs + router; activated per token is one MLP + router.
                self.assertEqual(total, base + (e-1)*dense_mlp + w*e)
                moe = net.blocks[0].moe
                net.train(); logits = net(self.ids)
                self.assertTrue(torch.isfinite(logits).all())
                self.assertAlmostEqual(net.moe_load.sum().item(), 1.0, places=6)
                self.assertGreater(net.moe_aux.item(), 0.0)
                (logits.logsumexp(-1).sum() + net.moe_aux).backward()
                self.assertIsNotNone(moe.router.weight.grad); self.assertNotEqual(moe.router.weight.grad.abs().sum().item(), 0.0)
                # Reference: each token goes through its argmax expert, scaled by that probability.
                x = torch.randn(2, 5, w, dtype=torch.double)
                with torch.no_grad():
                    got = moe(x)
                    pr = torch.softmax(moe.router(x), -1); g, i = pr.max(-1)
                    ref = torch.stack([torch.stack([
                        g[b, t] * (torch.nn.functional.gelu(x[b, t] @ moe.w1[i[b, t]] + moe.b1[i[b, t]], approximate='tanh')
                                   @ moe.w2[i[b, t]] + moe.b2[i[b, t]]) for t in range(5)]) for b in range(2)])
                torch.testing.assert_close(got, ref)
                # Still causal.
                net.eval(); changed = self.ids.clone(); changed[:, 3:] = (changed[:, 3:] + 1) % c['vocab']
                with torch.no_grad():
                    torch.testing.assert_close(net(self.ids)[:, :3], net(changed)[:, :3], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            Decoder(**c, experts=1)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_padded_heads_match_cpu(self):
        cpu = Decoder(**self.cfg).eval()
        gpu = Decoder(**self.cfg).cuda().eval()
        gpu.load_state_dict(cpu.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(gpu(self.ids.cuda()).cpu(), cpu(self.ids),
                                       rtol=2e-4, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
