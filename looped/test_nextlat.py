import unittest

import torch

if __package__:
    from .model import Decoder
    from .nextlat import LatentDynamics, nextlat_losses
else:
    from model import Decoder
    from nextlat import LatentDynamics, nextlat_losses


class NextLatTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.net = Decoder(vocab=11, context=9, width=12, heads=3, mlp=17, loops=2, tied=False, dropout=0.0).double()
        self.net.nextlat_dyn = LatentDynamics(12, 20).double()
        self.x = torch.randint(0, 11, (3, 9))
        self.y = torch.full_like(self.x, -1); self.y[:, 4:] = torch.randint(0, 11, (3, 5))

    def test_hidden_is_prelogit(self):
        logits, h = self.net(self.x, return_hidden=True)
        torch.testing.assert_close(logits, self.net.lm_head(h))
        torch.testing.assert_close(logits, self.net(self.x))

    def test_dynamics_and_reference(self):
        logits, h = self.net(self.x, return_hidden=True)
        dyn = self.net.nextlat_dyn
        for d in (1, 2):
            l_h, l_kl = nextlat_losses(self.net, dyn, self.x, self.y, h, logits, d)
            # Reference rollout written out explicitly.
            e = self.net.wte(self.x); W = self.net.lm_head.weight
            cur = h
            refs_h, refs_kl = [], []
            for i in range(1, d + 1):
                cur = dyn(cur[:, :-1], e[:, i:])
                tgt = h[:, i:]
                refs_h.append(torch.nn.functional.smooth_l1_loss(cur, tgt))
                m = self.y[:, i:] != -1
                post = torch.log_softmax(logits[:, i:][m], -1); prior = torch.log_softmax(cur[m] @ W.T, -1)
                refs_kl.append((post.exp() * (post - prior)).sum(-1).mean())
            torch.testing.assert_close(l_h, sum(refs_h) / d)
            torch.testing.assert_close(l_kl, sum(refs_kl) / d)
            self.assertGreaterEqual(l_kl.item(), 0.0)

    def test_stop_gradients(self):
        logits, h = self.net(self.x, return_hidden=True)
        h.retain_grad()
        l_h, l_kl = nextlat_losses(self.net, self.net.nextlat_dyn, self.x, self.y, h, logits, 1)
        (l_h + l_kl).backward()
        # Targets are stop-gradient: the last position only ever appears as a target, so it gets no gradient.
        self.assertEqual(h.grad[:, -1].abs().sum().item(), 0.0)
        self.assertGreater(h.grad[:, :-1].abs().sum().item(), 0.0)
        # The KL output head is frozen; the tied embedding still gets gradient via the dynamics' token input.
        self.net.zero_grad()
        logits, h = self.net(self.x, return_hidden=True)
        _, l_kl = nextlat_losses(self.net, self.net.nextlat_dyn, self.x, self.y, h.detach(), logits.detach(), 1)
        l_kl.backward()
        self.assertIsNotNone(self.net.nextlat_dyn.layers[0].weight.grad)
        # With h and logits detached, the only path into wte is the next-token embedding input, not the head.
        g = self.net.wte.weight.grad
        rows_used = torch.zeros(11, dtype=torch.bool); rows_used[self.x[:, 1:].unique()] = True
        self.assertEqual(g[~rows_used].abs().sum().item(), 0.0)


if __name__ == '__main__':
    unittest.main()
