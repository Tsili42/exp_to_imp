"""Static tree invariants, teacher-forcing boundaries and greedy recursive rollouts."""
import unittest

import torch

from looped.data import batch, evaluate
from looped.model import Decoder
from looped.recursive import frames, teacher_frames
from looped.train import curriculum_ends


class RecursiveLeftTests(unittest.TestCase):
    def test_version_b(self):
        self.assertEqual([f.args for f in frames(8, 1)],
                         [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)])
        # Removed a: e gets raw x1,x2 plus b. Removed b: e gets four raw symbols.
        self.assertEqual(frames(8, 2)[3].args, (0, 1, 8))
        self.assertEqual(frames(8, 3)[2].args, (0, 1, 2, 3))
        self.assertEqual(frames(8, 6)[-1].args, (0, 1, 2, 3, 8))
        self.assertEqual(frames(8, 7)[-1].args, tuple(range(8)))
        self.assertEqual(curriculum_ends(50000, 25, 'recursive-left'),
                         list(range(2000, 48000, 2000)) + [50000])
        self.assertEqual(curriculum_ends(8, 2, 'recursive-left'), [8])
        for T, stage in ((1, 1), (8, 0), (8, 8)):
            with self.assertRaises(ValueError):
                frames(T, stage)

    def test_every_frame_partitions_its_span_in_order(self):
        for T in (2, 3, 5, 8, 15, 25):
            spans = [(f.start, f.stop) for f in frames(T, 1)]
            self.assertEqual(spans, sorted(spans, key=lambda s: (s[1]-s[0], s[0])))
            for k in range(1, T):
                plan = frames(T, k)
                self.assertEqual(len(plan), T-k)
                self.assertEqual([(f.start, f.stop) for f in plan], spans[k-1:])
                sources = [(j, j+1) for j in range(T)]
                for frame in plan:
                    pos = frame.start
                    for col in frame.args:
                        self.assertTrue(0 <= col < len(sources))
                        lo, hi = sources[col]
                        self.assertEqual(lo, pos)
                        pos = hi
                    self.assertEqual(pos, frame.stop)
                    sources.append((frame.start, frame.stop))
                self.assertEqual(sources[-1], (0, T))
                self.assertEqual(sorted(c for f in plan for c in f.args), list(range(len(sources)-1)))

    def test_teacher_frames_and_final_dense_equivalence(self):
        for T, n in ((8, 3), (15, 5), (25, 3)):
            def draw(stage, curriculum):
                return batch(n, T, 3, stage, curriculum, 'cpu', torch.Generator().manual_seed(17))
            direct = draw(1, 'none')
            raw = direct[0][:, :T]
            for k in range(1, T):
                plan = frames(T, k)
                x, y, final = draw(k, 'recursive-left')
                self.assertTrue(torch.equal(final, direct[2]))
                self.assertEqual(x.size(0), 3*len(plan))
                for b, inputs in enumerate(raw.tolist()):
                    ids = list(inputs)
                    for i, f in enumerate(plan):
                        row = b*len(plan) + i
                        args = [ids[j] for j in f.args]
                        gold = n + sum(inputs[f.start:f.stop]) % n
                        ids.append(gold)
                        self.assertEqual(x[row, :len(args)+1].tolist(), args + [n])
                        labels = [-1]*len(args) + [gold]
                        if i == len(plan)-1:
                            self.assertEqual(x[row, len(args)+1].item(), gold)
                            labels.append(2*n)
                        self.assertEqual(y[row].tolist(), labels + [-1]*(x.size(1)-len(labels)))
            for actual, expected in zip(draw(T-1, 'recursive-left'), direct):
                self.assertTrue(torch.equal(actual, expected))

    def test_returned_state_is_an_id_not_child_hidden_state(self):
        # Change raw sum by 3 and keep the two returned C3 token IDs identical.
        raw = torch.tensor([[0, 1, 1, 2], [2, 2, 1, 2]])
        x, _, _ = teacher_frames(raw, 3, 1)
        self.assertFalse(torch.equal(x[0], x[3]))
        self.assertEqual(x[2].tolist(), [4, 3, 3, 4])
        self.assertTrue(torch.equal(x[2], x[5]))
        model = Decoder(7, 9, width=12, heads=3, mlp=16, loops=4, dropout=0).eval()
        with torch.no_grad():
            scores = model(x)
            torch.testing.assert_close(scores[2], scores[5])
            # Neither future teacher answers nor padding can influence the query.
            torch.testing.assert_close(scores[2, 2], model(x[2:3, :3])[0, 2], atol=1e-6, rtol=1e-5)

    def test_generated_children_drive_parent_and_invalid_returns_fail(self):
        class Script(torch.nn.Module):
            def __init__(self, first):
                super().__init__()
                self.first = first
                self.seen = []

            def forward(self, ids):
                self.seen.append(ids.tolist())
                i = len(self.seen)
                if i == 1:
                    answer = self.first
                elif i == 2:
                    answer = 3
                elif i == 3:
                    answer = ids[0, 0].item()  # propagate left return, right is zero
                else:
                    answer = 6
                logits = torch.zeros(*ids.shape, 7)
                logits[..., answer] = 1
                return logits

        for first in (3, 4, 0, 6):
            model = Script(first)
            scores = evaluate(model, 3, 4, 1, 'recursive-left', 'cpu', seed=0,
                              examples=1, p=0., expected_length=4)
            self.assertTrue(model.training)
            self.assertEqual(scores['paper_acc'], float(first == 3))
            self.assertEqual(scores['strict_acc'], 0.)
            self.assertEqual(scores['length_and_final_acc'], float(first == 3))
            if first in (0, 6):
                self.assertEqual(len(model.seen), 1)
            else:
                self.assertEqual(model.seen[2], [[first, 3, 3]])
                self.assertEqual(scores['mean_emitted_length'], 4.)

    def test_mixed_batch_reindexes_children_after_an_invalid_return(self):
        class Mixed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, ids):
                self.calls.append(ids.tolist())
                # First child returns residues 1,0,2. Second child fails on
                # the middle tree; the other trees sum to 0 and 1 respectively.
                outputs = ([4, 3, 5], [5, 6, 5], [3, 4], [6, 6])
                answer = torch.tensor(outputs[len(self.calls)-1])
                logits = torch.zeros(*ids.shape, 7)
                logits[torch.arange(len(ids)), -1, answer] = 1
                return logits

        model = Mixed()
        result = evaluate(model, 3, 4, 1, 'recursive-left', 'cpu', seed=0,
                          examples=3, p=0., expected_length=4)
        self.assertEqual(model.calls[2], [[4, 5, 3], [5, 5, 3]])
        self.assertEqual(result['paper_acc'], 1/3)
        self.assertEqual(result['recursive_strict_acc'], 1/3)
        self.assertEqual(result['root_first_acc'], 1/3)
        self.assertEqual(result['length_rate'], 2/3)
        self.assertEqual(result['mean_emitted_length'], 10/3)

    def test_early_root_eos_is_not_a_correct_zero_answer(self):
        class EarlyEOS(torch.nn.Module):
            def forward(self, ids):
                scores = torch.zeros(*ids.shape, 7)
                # Both leaves return state zero; the parent emits no state.
                scores[..., 6 if (ids[:, 0] == 3).all() else 3] = 1
                return scores

        result = evaluate(EarlyEOS(), 3, 4, 1, 'recursive-left', 'cpu', seed=0,
                          examples=4, p=0., expected_length=4)
        self.assertEqual(result['paper_acc'], 0.)
        self.assertEqual(result['eos_rate'], 1.)
        self.assertEqual(result['mean_emitted_length'], 3.)
        self.assertEqual(result['length_rate'], 0.)

    def test_final_eval_is_unrestricted(self):
        class Immediate(torch.nn.Module):
            def forward(self, ids):
                scores = torch.zeros(*ids.shape, 7)
                scores[..., 3 if ids.size(1) == 9 else 6] = 1
                return scores

        def score(k, curriculum):
            return evaluate(Immediate(), 3, 8, k, curriculum, 'cpu', seed=7,
                            examples=5, batch_size=3, p=0., expected_length=2)
        result = score(7, 'recursive-left')
        self.assertEqual(result, score(1, 'none'))
        self.assertEqual(result['strict_acc'], 1.)
