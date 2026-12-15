import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from looped import train
from looped.data import batch
from looped.model import Decoder
from looped.self_training import cached_logits, generate, make_stage, shifted_inputs, student_batch


class SelfTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.model = Decoder(7, 11, 16, 4, 32, 4, tied=False).eval()

    def test_wrong_labels_survive_shift(self):
        symbols = torch.tensor([[0, 0, 0, 0, 0]])
        trace = torch.tensor([[3, 4, 5]])
        x, y = student_batch(shifted_inputs(symbols, 3, trace), 3, 5)
        self.assertEqual(x.tolist(), [[0]*5 + [3, 4, 5]])
        self.assertEqual(y.tolist(), [[-1]*5 + [4, 5, 6]])
        # Even the final direct target is generated, never recomputed from x.
        self.assertEqual(student_batch(shifted_inputs(symbols, 3, trace[:, 1:]), 3, 5)[1].tolist(),
                         [[-1]*5 + [5, 6]])

    @torch.no_grad()
    def test_cache_and_greedy_trace_match_full_prefix(self):
        s = torch.randint(3, (7, 5))
        trace, invalid, missed = generate(self.model, s, 3, 2)
        x = torch.cat((s, s.new_full((7, 1), 3)), 1)
        cache = []
        for j in range(6):
            logits = self.model(x)[:, -1]
            inc = cached_logits(self.model, x if not j else x[:, -1:], 5+j if j else 0, cache)
            torch.testing.assert_close(inc, logits, atol=1e-6, rtol=1e-5)
            if j < 5:
                greedy = logits[:, 3:6].argmax(-1) + 3
                self.assertTrue(trace[:, j].equal(greedy))
                self.assertTrue(invalid[:, j].equal(greedy != logits.argmax(-1)))
                x = torch.cat((x, greedy[:, None]), 1)
        self.assertTrue(missed.equal(logits.argmax(-1) != 6))

    def test_oracle_limit_and_rng(self):
        g = torch.Generator().manual_seed(2)
        ref = torch.Generator().manual_seed(2)
        self.model.train()
        def oracle(m, symbols, n, stage):
            self.assertFalse(m.training)
            self.assertFalse(torch.is_grad_enabled())
            trace = (symbols.cumsum(1) % n + n)[:, stage-2:]
            return trace, trace < 0, trace[:, -1] < 0
        rng = torch.get_rng_state()
        with patch('looped.self_training.generate', oracle):
            for k in range(2, 6):
                xs, report = make_stage(self.model, 3, 5, k, 4, 8, 'cpu', g, chunk=11)
                self.assertEqual(report['exact_suffix'], 32)
                self.assertEqual(report['correct_per_state'], [32]*(6-k))
                self.assertEqual(sum(r[0] for r in report['final_offset_by_sum']), 32)
                for x in xs:
                    a, b = student_batch(x, 3, 5)
                    i, j, _ = batch(3, 5, 8, k, 'left', 'cpu', ref)
                    self.assertTrue(a.equal(i) and b.equal(j))
        self.assertTrue(self.model.training and g.get_state().equal(ref.get_state()))
        self.assertTrue(rng.equal(torch.get_rng_state()))

    def test_midstage_resume_same_teacher_and_student(self):
        with tempfile.TemporaryDirectory() as folder:
            def run(tag, *more):
                args = ('train --arch untied --loops 4 --device cpu --precision fp32 --T 4 --n 3 '
                        '--steps 12 --batch-size 5 --width 16 --heads 4 --mlp 32 '
                        '--eval-examples 5 --probe-examples 5 --out').split()
                out = Path(folder)/tag
                with patch.object(sys, 'argv', [*args, str(out), *more]), redirect_stdout(io.StringIO()):
                    train.main(train.parse())
                return torch.load(out/'last.pt', weights_only=True)
            full = run('full', '--self-train')
            vanilla = run('base', '--stop-after', '3')
            first = run('split', '--self-train', '--stop-after', '3')
            self.assertTrue(all(w.equal(first['model'][k]) for k,w in vanilla['model'].items()))
            mid = run('split', '--self-train', '--resume', '--stop-after', '5')
            self.assertEqual(mid['self_inputs'].shape, (3, 5, 8))
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                run('split', '--resume')
            final = run('split', '--self-train', '--resume')
            self.assertTrue(all(w.equal(final['model'][k]) for k,w in full['model'].items()))
            self.assertTrue(full['data_rng'].equal(final['data_rng']))
