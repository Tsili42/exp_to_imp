"""Structural, supervision and full-rollout checks for root-first contraction."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looped import train
from looped.data import batch, evaluate
from looped.model import Decoder
from looped.recursive import frames, position_mode, teacher_frames, teacher_positions, top_down_loss

TOP = 'recursive-top-down'


class TopDownTests(unittest.TestCase):
    def test_example_and_odd_horizon(self):
        def root(T, k):
            plan = frames(T, k, TOP)
            return [j+1 if j < T else (plan[j-T].start+1, plan[j-T].stop) for j in plan[-1].args]

        a, b, c, d = (1, 2), (3, 4), (5, 6), (7, 8)
        e, g = (1, 4), (5, 8)
        self.assertEqual([root(8,k) for k in range(1,8)], [
            [e,g], [a,b,g], [a,b,c,d], [1,2,b,c,d], [1,2,3,4,c,d],
            [1,2,3,4,5,6,d], list(range(1,9))])
        self.assertEqual(root(25,2), [(1,6),(7,12),(13,25)])  # left first, not longest first
        self.assertEqual(root(25,22), [*range(1,22),(22,23),(24,25)])
        self.assertEqual(root(25,23), [*range(1,24),(24,25)])
        self.assertEqual(root(25,24), list(range(1,26)))
        self.assertEqual(train.curriculum_ends(50000,25,TOP), list(range(2000,48000,2000))+[50000])
        self.assertEqual(train.curriculum_ends(50000,15,TOP)[-2:], [43332,50000])
        for T,k in ((1,1),(8,0),(8,8)):
            with self.assertRaises(ValueError):
                frames(T,k,TOP)

    def test_every_transition_expands_one_frontier_node(self):
        for T in range(2,34):
            self.assertEqual(frames(T,1,TOP), frames(T,1))
            previous = None
            for k in range(1,T):
                plan = frames(T,k,TOP)
                self.assertEqual(len(plan), T-k)
                self.assertTrue(all(len(f.args)==2 for f in plan[:-1]))
                self.assertEqual(len(plan[-1].args), k+1)
                # Resolve indices without using the planner's construction.
                spans = [(i,i+1) for i in range(T)]
                deps = {}
                for f in plan:
                    args = [spans[j] for j in f.args]
                    self.assertEqual((args[0][0],args[-1][1]), (f.start,f.stop))
                    self.assertTrue(all(l[1]==r[0] for l,r in zip(args,args[1:])))
                    spans.append((f.start,f.stop))
                    deps[f.start,f.stop] = args
                self.assertEqual(spans[-1], (0,T))
                self.assertEqual(sorted(j for f in plan for j in f.args), list(range(len(spans)-1)))
                if previous:
                    removed, = previous.keys() - deps.keys()
                    old_root = previous[0,T]
                    i = old_root.index(removed)
                    self.assertEqual(deps[0,T], old_root[:i] + previous[removed] + old_root[i+1:])
                    for span in deps.keys() - {(0,T)}:
                        self.assertEqual(deps[span], previous[span])
                previous = deps

    def test_supervision_and_positions(self):
        self.assertEqual(position_mode(TOP), 'endpoint')
        self.assertEqual(position_mode('recursive-left'), 'local')
        for n,T in ((3,2),(3,15),(5,25)):
            raw = torch.randint(n, (3,T), generator=torch.Generator().manual_seed(9))
            for k in range(1,T):
                plan = frames(T,k,TOP)
                x,y,final = teacher_frames(raw,n,k,TOP)
                pos = teacher_positions(T,k,TOP,len(raw),'cpu')
                self.assertEqual(x.shape,pos.shape)
                self.assertEqual((y!=-1).sum().item(), len(raw)*(T-k+1))
                for tree,symbols in enumerate(raw.tolist()):
                    for i,f in enumerate(plan):
                        row = tree*len(plan)+i
                        args, ids = [], []
                        for j in f.args:
                            if j<T:
                                args.append(symbols[j]); ids.append(j)
                            else:
                                child=plan[j-T]
                                args.append(n+sum(symbols[child.start:child.stop])%n); ids.append(child.stop-1)
                        gold=n+sum(symbols[f.start:f.stop])%n
                        inputs, targets, positions = args+[n], [-1]*len(args)+[gold], ids+[T]
                        if i==len(plan)-1:
                            inputs.append(gold); targets.append(2*n); positions.append(T+1)
                            self.assertEqual(final[tree].item(), gold)
                        self.assertEqual(x[row,:len(inputs)].tolist(), inputs)
                        self.assertEqual(pos[row,:len(inputs)].tolist(), positions)
                        self.assertEqual(y[row].tolist(), targets+[-1]*(y.size(1)-len(targets)))
            direct = batch(n,T,3,1,'none','cpu',torch.Generator().manual_seed(9))
            for got,expected in zip((x,y,final),direct):
                torch.testing.assert_close(got,expected)
            self.assertEqual(pos.tolist(), [list(range(T+2))]*3)

    def test_unpadded_children_match_padded_loss_and_gradient(self):
        torch.manual_seed(19)
        for tied in (True,False):
            model=Decoder(7,17,width=12,heads=3,mlp=20,loops=4,tied=tied,dropout=0).double()
            params=tuple(model.parameters())
            for k in (1,4,6):
                x,y,_=teacher_frames(torch.randint(3,(3,8)),3,k,TOP)
                for pos in (None,teacher_positions(8,k,TOP,3,'cpu')):
                    scores=model(x,position_ids=pos)
                    reference=F.cross_entropy(scores.flatten(0,1),y.flatten(),ignore_index=-1)
                    grouped=top_down_loss(model,x,y,frames(8,k,TOP),pos)
                    torch.testing.assert_close(grouped,reference,atol=1e-12,rtol=1e-11)
                    torch.testing.assert_close(torch.autograd.grad(grouped,params),
                                               torch.autograd.grad(reference,params),atol=1e-11,rtol=1e-9)

    def test_grouped_loss_rejects_wrong_frame_layout(self):
        raw = torch.zeros((2,8),dtype=torch.long)
        for mode,k in (('recursive-left',2),(TOP,7)):
            x,y,_ = teacher_frames(raw,3,k,mode)
            with self.assertRaisesRegex(ValueError,'binary children'):
                top_down_loss(None,x,y,frames(8,k,mode))

    def test_wrong_generated_child_is_not_corrected_and_invalid_child_drops_out(self):
        class Script(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen=[]

            def forward(self, ids, *, position_ids=None):
                self.seen.append((ids.tolist(),position_ids.tolist() if position_ids is not None else None))
                answers=([4,6,3],[4,3],[6,6])[len(self.seen)-1]
                out=torch.zeros(len(ids),1,7)
                out[torch.arange(len(ids)),0,answers]=1
                return out

        for mode in (None,'local'):
            net=Script()
            result=evaluate(net,3,4,2,TOP,'cpu',seed=1,p=0.,examples=3,expected_length=3,
                            recursive_positions=mode)
            self.assertEqual(net.seen[1][0], [[0,0,4,3],[0,0,3,3]])
            self.assertEqual([p for _,p in net.seen], [[2,3,4],[0,1,3,4],[0,1,3,4,5]] if mode is None else [None]*3)
            self.assertEqual(result['paper_acc'],1/3)
            self.assertEqual(result['recursive_strict_acc'],1/3)
            self.assertEqual(result['strict_acc'],0.)
            self.assertEqual(result['length_rate'],2/3)
            self.assertTrue(net.training)

    def test_rollout_teacher_alignment_and_dense_finish(self):
        class Oracle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls=[]

            def forward(self, ids, *, position_ids=None):
                self.calls.append((ids.clone(),position_ids))
                answer=ids[:,:-1].sum(1)%n+n if len(self.calls)<=len(plan) else ids.new_full((len(ids),),2*n)
                return F.one_hot(answer,2*n+1).unsqueeze(1).float()

        for T,n in ((2,3),(15,3),(25,5)):
            for k in range(1,T):
                plan=frames(T,k,TOP)
                net=Oracle()
                result=evaluate(net,n,T,k,TOP,'cpu',seed=57,examples=5,p=.8,expected_length=T-k+1)
                self.assertEqual(result['paper_acc'],1.)
                self.assertEqual(result['strict_acc'],float(k==T-1))
                self.assertEqual(result['length_and_final_acc'],1.)
                x,_,_=batch(n,T,5,k,TOP,'cpu',torch.Generator().manual_seed(57),p=.8)
                pos=teacher_positions(T,k,TOP,5,'cpu')
                self.assertEqual(len(net.calls), len(plan)+1)
                for i,(ids,used) in enumerate(net.calls):
                    f=min(i,len(plan)-1)
                    width=len(plan[f].args)+1+int(i==len(plan))
                    torch.testing.assert_close(ids,x[f::len(plan),:width])
                    if k==T-1:
                        self.assertIsNone(used)
                    else:
                        torch.testing.assert_close(used,pos[f,:width])

    def test_no_eos_sparse_positions_never_overflow(self):
        class NeverStops(torch.nn.Module):
            context=10

            def forward(self, ids, *, position_ids):
                assert position_ids.shape==(ids.size(1),)
                assert 0<=position_ids.min() and position_ids.max()<self.context
                assert (position_ids[1:]>position_ids[:-1]).all()
                scores=torch.zeros(len(ids),1,7); scores[...,3]=1
                return scores

        result=evaluate(NeverStops(),3,8,1,TOP,'cpu',seed=0,p=0.,examples=3,batch_size=2)
        self.assertEqual(result['paper_acc'],0.)
        self.assertEqual(result['mean_emitted_length'],81.)
        self.assertEqual(result['eos_rate'],0.)

    def test_cli_schedule_resume_and_bias_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            argv=['train','--curriculum',TOP,'--device','cpu','--precision','fp32','--n','3',
                  '--T','5','--steps','10','--loops','2','--width','12','--heads','3','--mlp','16',
                  '--stage-eval','3','--eval-examples','3','--batch-size','2','--seed','92',
                  '--bias-sweep','--out',folder]
            def run(*more):
                with patch.object(sys,'argv',argv+list(more)),redirect_stdout(io.StringIO()):
                    train.main(train.parse())
            run('--stop-after','3')
            with self.assertRaisesRegex(ValueError,'configuration mismatch'):
                run('--resume','--recursive-positions','local')
            run('--resume')
            rows=[json.loads(x) for x in (Path(folder)/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([(r['done'],r['config']['recursive_positions']) for r in rows if r['event']=='setup'],
                             [(0,'endpoint'),(3,'endpoint')])
            starts=[r for r in rows if r['event']=='stage']
            self.assertEqual([r['root_operands'] for r in starts],[2,3,4,5])
            self.assertEqual([r['step'] for r in rows if r['event']=='stage_eval'],[2,4,6,10])
            self.assertTrue(all(r['prompt_position_ids'][-1][-1]==5 for r in starts))
            self.assertFalse(any(r['event']=='probe' for r in rows))
            self.assertEqual(set(rows[-2]['scores']),{'uniform','0.8','0.2','0.4','0.6'})
            self.assertEqual((rows[-1]['event'],rows[-1]['stage']),('final',4))
