"""Online cyclic-counter internalization. Run with `python -m looped.train`."""
import argparse
from bisect import bisect_right
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time
import sys

import torch
from torch.nn import functional as F

from .data import CURRICULA, batch, evaluate
from .loop_schedule import progressive_passes
from .self_training import make_stage, student_batch
from .model import Decoder
from .nextlat import LatentDynamics, nextlat_losses
from .position_transfer import transfer_retained_
from .recursive import (RECURSIVE_CURRICULA, endpoint_prompts, frames, position_mode,
                        teacher_positions, top_down_loss)


def stage_ends(steps, stages):
    if steps < stages or stages < 1:
        raise ValueError('Need at least one update per stage')
    base, extra = divmod(steps, stages)
    return [i * base + max(0, i - (stages - extra)) for i in range(1, stages+1)]


def curriculum_ends(steps, T, curriculum):
    if curriculum in RECURSIVE_CURRICULA:
        if T < 2:
            raise ValueError(f'{curriculum} requires T >= 2')
        # T-1 active nodes initially. No extra optimizer reset for the
        # additional direct-answer budget after the last contraction.
        slots = stage_ends(steps, T)
        return slots[:-2] + [steps]
    return stage_ends(steps, T if curriculum in ('left', 'right', 'inductive') else 1)


def first_state_probe(model, args, stage, p, device):
    """Accuracy of first predicted state vs exact raw sum of its input prefix."""
    # At left or inductive stage k, the first predicted state is q_k.
    k = stage if args.curriculum in ('left', 'inductive') else (args.T if args.curriculum == 'none' or (args.curriculum == 'right' and stage == args.T) else 1)
    g = torch.Generator(device=device).manual_seed(500000 + stage + (0 if p is None else 1000))
    counts = torch.zeros((args.n-1)*k+1, dtype=torch.long, device=device)
    hits = torch.zeros_like(counts)
    for start in range(0, args.probe_examples, args.batch_size):
        x, _, _ = batch(args.n, args.T, min(args.batch_size,args.probe_examples-start), stage, args.curriculum, device, g, p=p)
        sums = x[:, :k].sum(-1)
        pred = model(x[:, :args.T+1])[:, -1].argmax(-1)
        counts.scatter_add_(0, sums, torch.ones_like(sums))
        hits.scatter_add_(0, sums, (pred == args.n + sums.remainder(args.n)).long())
    return {'prefix': k, 'correct_by_raw_sum': hits.tolist(), 'n_by_raw_sum': counts.tolist(), 'acc': hits.sum().item()/args.probe_examples}


def main(a):
    if a.self_train and (a.curriculum != 'left' or a.arch != 'untied' or a.experts or
                         a.train_distribution != 'uniform' or a.position_transfer != 'none' or
                         a.input_injection != 'none' or a.loop_norm != 'none'):
        raise ValueError('--self-train requires the standard dense untied uniform left setup')
    if not math.isfinite(a.attention_entropy) or a.attention_entropy < 0:
        raise ValueError('--attention-entropy must be a finite nonnegative coefficient')
    if a.switch_eval < 0 or a.stage_eval < 0:
        raise ValueError('Evaluation counts must be nonnegative')
    if a.switch_eval and a.position_transfer == 'none':
        raise ValueError('--switch-eval requires --position-transfer retained')
    if a.position_transfer != 'none' and a.curriculum not in ('left','right'):
        raise ValueError('Position transfer and switch evaluation require left or right removal')
    if a.ood_diagnostics and a.curriculum != "left":
        raise ValueError("--ood-diagnostics probes q_k and requires left removal")
    if a.loop_schedule == 'progressive' and (a.arch, a.curriculum, a.layers_per_loop) != ('tied', 'left', 1):
        raise ValueError('progressive schedule is defined for one tied block and left removal')
    recursive = a.curriculum in RECURSIVE_CURRICULA
    a.recursive_positions = position_mode(a.curriculum, a.recursive_positions)
    anchored = a.recursive_positions == 'endpoint'
    if a.short_row_attention and not recursive:
        raise ValueError('--short-row-attention requires a recursive curriculum')
    if recursive and (a.experts or a.attention_entropy or a.nextlat_h or a.nextlat_kl):
        raise ValueError('recursive curricula use isolated frames; MoE, attention entropy and NextLat require flat traces')
    ends = curriculum_ends(a.steps, a.T, a.curriculum)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(a.seed)
    if a.precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('bf16 training requires a bf16-capable CUDA GPU')
    def precision():
        return torch.autocast('cuda', torch.bfloat16) if a.precision == 'bf16' else nullcontext()
    if min(a.batch_size,a.eval_examples,a.probe_examples,a.log_every,a.checkpoint_every) < 1:
        raise ValueError('Counts and intervals must be positive')
    a.out.mkdir(exist_ok=True, parents=True)
    # Do not mix unrelated runs in a directory. Serialize only scientific config.
    cfg = {k:v for k,v in vars(a).items() if k not in ('out','resume','stop_after','log_every','checkpoint_every')}
    ckpt = a.out/'last.pt'
    if not a.resume and (ckpt.exists() or (a.out/'metrics.jsonl').exists()):
        raise ValueError('Use a fresh --out or --resume')
    g = torch.Generator(device=device).manual_seed(10000 + a.seed)
    mixture_g = (torch.Generator(device=device).manual_seed(300000 + a.seed)
                 if a.train_distribution == 'broad' else None)
    context = a.T+2 if a.curriculum == 'none' else 2*a.T+1
    model = Decoder(2*a.n+1,context,a.width,a.heads,a.mlp,a.loops,a.arch == 'tied',a.dropout,
                    layers_per_loop=a.layers_per_loop,input_injection=a.input_injection,experts=a.experts,
                    loop_norm=a.loop_norm).to(device)
    if a.short_row_attention:
        for block in model.blocks:
            block.attn.short_rows = True
    nextlat = a.nextlat_h > 0 or a.nextlat_kl > 0
    if nextlat:
        # Registered as a submodule so it is optimised, checkpointed and reset with everything else.
        model.nextlat_dyn = LatentDynamics(a.width, a.nextlat_hidden).to(device)
    def optimizer():
        # Same AdamW for every parameter; only the input-injection scalar may get its own weight decay.
        alpha = [model.inject_alpha] if model.inject_alpha is not None else []
        rest = [q for q in model.parameters() if all(q is not x for x in alpha)]
        groups = [dict(params=rest, weight_decay=0.01)] + ([dict(params=alpha, weight_decay=a.inject_alpha_decay)] if alpha else [])
        return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9,0.95), fused=device.type=='cuda')
    def switch_scores(k):
        # Same prompts and NEW length on both sides of the copy. evaluate() runs
        # in eval mode with a private generator and never constrains decoding.
        if not a.switch_eval:
            return None
        with precision():
            return evaluate(model, a.n, a.T, k, a.curriculum, device,
                            seed=800000+k, examples=a.switch_eval, batch_size=a.batch_size,
                            expected_length=a.T-k+2)

    opt = optimizer()
    stage = None
    self_inputs = None
    done = 0
    arch_label = f'{a.arch}{a.loops}' if a.layers_per_loop == 1 else f'{a.arch}{a.layers_per_loop}x{a.loops}'
    depths = [a.loops if a.loop_schedule == 'fixed' else progressive_passes(k, a.T, a.loops)
              for k in range(1, len(ends) + 1)]
    if a.loop_schedule != 'fixed':
        arch_label += '-' + a.loop_schedule
    if a.input_injection != 'none':
        arch_label += '-inj'
    if a.experts:
        arch_label += f'-moe{a.experts}'
    if a.nextlat_h > 0 or a.nextlat_kl > 0:
        arch_label += f'-nextlat{a.nextlat_h:g}-{a.nextlat_kl:g}-d{a.nextlat_d}'
    if a.loop_norm != 'none':
        arch_label += f'-{a.loop_norm}loopnorm'
    if a.position_transfer != 'none':
        arch_label += '-pos-' + a.position_transfer
    if a.attention_entropy:
        arch_label += f'-attnent{a.attention_entropy:g}'
    if recursive and a.recursive_positions != position_mode(a.curriculum):
        arch_label += '-pos-' + a.recursive_positions
    run = f'C{a.n}-T{a.T}-{arch_label}-{a.curriculum}-s{a.seed}'
    if a.self_train:
        run += '-self'
    if a.ood_diagnostics or a.bias_sweep or mixture_g is not None:
        run += f'-{a.train_distribution}'
    def emit(kind, **kw):
        row = {'event':kind,'run':run,'active_loops':model.active_loops,**kw}
        line = json.dumps(row, allow_nan=False, separators=(',',':'))
        sys.stdout.write(line + "\n"); sys.stdout.flush()
        with (a.out/'metrics.jsonl').open('a') as f:
            print(line,file=f)
    def save():
        tmp = ckpt.with_suffix('.tmp')
        # Mid-stage resumes must use the *old* frozen teacher's dataset, not
        # regenerate it from the partially updated student. No teacher checkpoint.
        pending = self_inputs if a.self_train and done not in ends else None
        torch.save(dict(cfg=cfg, self_inputs=pending, model=model.state_dict(), opt=opt.state_dict(), done=done, stage=stage,
                        data_rng=g.get_state(), mixture_rng=mixture_g.get_state() if mixture_g is not None else None,
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None), tmp)
        os.replace(tmp,ckpt)
    if a.resume:
        s = torch.load(ckpt, map_location='cpu', weights_only=True)
        s['cfg'].setdefault('self_train', False)
        s['cfg'].setdefault('recursive_positions', 'local')
        s['cfg'].setdefault('short_row_attention', False)
        s['cfg'].setdefault('attention_entropy', 0.)
        s['cfg'].setdefault('position_transfer','none')
        s['cfg'].setdefault('bias_sweep',False)
        s['cfg'].setdefault('switch_eval',0)
        s['cfg'].setdefault('loop_schedule', 'fixed')
        s['cfg'].setdefault('layers_per_loop', 1)  # pre-stack checkpoints
        s['cfg'].setdefault('ood_diagnostics',False)
        s['cfg'].setdefault('train_distribution','uniform')
        if s['cfg'] != cfg:
            raise ValueError('Checkpoint configuration mismatch')
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
        if mixture_g is not None: mixture_g.set_state(s['mixture_rng'])
        g.set_state(s['data_rng']); torch.set_rng_state(s['cpu_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(s['cuda_rng'], device)
        stage, done = s['stage'], s['done']
        if a.self_train and stage > 1 and done not in ends:
            self_inputs = s['self_inputs'].to(device)
        del s
    model.set_active_loops(depths[(stage or 1) - 1])  # includes mid-stage resume / eval-only resume
    emit('setup',config=cfg,done=done,stage_passes=depths,parameters=sum(p.numel() for p in model.parameters()),
         unique_blocks=len(model.blocks), unrolled_depth=model.unrolled_depth,
         weight_decay_by_group=[(sum(q.numel() for q in g['params']), g['weight_decay']) for g in opt.param_groups],
         torch_version=str(torch.__version__),cuda=torch.version.cuda,
         hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
         commit=os.getenv('SOURCE_REVISION'))
    bucket = torch.zeros((),device=device); batches = 0; start_time=time.monotonic()
    nl_bucket = torch.zeros(2,device=device)
    if a.attention_entropy:
        # Rows: layers. Columns: H, self mass, H at q0, self mass at q0.
        attn_bucket = torch.zeros(model.unrolled_depth, 4, device=device)
        total_bucket = torch.zeros((), device=device)
    aux_bucket = torch.zeros((),device=device); load_bucket = torch.zeros(max(a.experts,1),device=device)
    while done < a.steps and (a.stop_after is None or done < a.stop_after):
        new_stage = bisect_right(ends,done)+1
        # Cached lookup, including the first update after a mid-stage resume.
        plan = frames(a.T, new_stage, a.curriculum) if recursive else ()
        if new_stage != stage:
            if stage is not None:
                if new_stage != stage + 1:
                    raise ValueError('Expected a single stage transition')
                if a.position_transfer == 'retained':
                    before = switch_scores(new_stage)
                    first, last = transfer_retained_(model.wpe.weight, a.T, new_stage, a.curriculum)
                    emit('position_transfer', step=done, stage=new_stage, first_dest=first, last_dest=last,
                         before=before, after=switch_scores(new_stage))
                opt = optimizer()
            stage = new_stage
            model.set_active_loops(depths[stage - 1])
            details = {}
            if recursive:
                details = dict(end_step=ends[stage-1], explicit_states=len(plan),
                               frames=[dict(f._asdict()) for f in plan],
                               root_operands=len(plan[-1].args))
                if anchored:
                    details['prompt_position_ids'] = endpoint_prompts(a.T, plan)
            emit('stage',step=done,stage=stage,**details)
            if a.self_train and stage > 1:
                started = time.monotonic()
                with precision():
                    self_inputs, audit = make_stage(model, a.n, a.T, stage, ends[stage-1]-done,
                                                    a.batch_size, device, g)
                emit('self_labels', step=done, stage=stage, teacher_stage=stage-1,
                     generation_seconds=time.monotonic()-started, **audit)
                start_time = time.monotonic()
        if a.self_train and stage > 1:
            x,y = student_batch(self_inputs[done - ends[stage-2]], a.n, a.T)
        else:
            x,y,_ = batch(a.n,a.T,a.batch_size,stage,a.curriculum,device,g,mixture_generator=mixture_g)
        # Once only the root remains, use the unmodified dense path.
        positions = (teacher_positions(a.T, stage, a.curriculum, a.batch_size, device)
                     if anchored and len(plan) > 1 else None)
        opt.zero_grad(set_to_none=True)
        with precision():
            attention_stats = [] if a.attention_entropy else None
            if a.curriculum == 'recursive-top-down' and len(plan) > 1:
                loss = top_down_loss(model, x, y, plan, positions)
            else:
                logits, hidden = model(x, return_hidden=True, attention_stats=attention_stats,
                                       position_ids=positions)
                loss = F.cross_entropy(logits.flatten(0,1), y.reshape(-1), ignore_index=-1)
            # mean_ce stays the task loss; the MoE load-balancing term is logged separately.
            total = loss if not a.experts else loss + a.moe_aux_coef * model.moe_aux
            if nextlat:
                l_h, l_kl = nextlat_losses(model, model.nextlat_dyn, x, y, hidden, logits, a.nextlat_d)
                total = total + a.nextlat_h * l_h + a.nextlat_kl * l_kl
                nl_bucket += torch.stack((l_h.detach().float(), l_kl.detach().float()))
            if attention_stats is not None:
                stats = torch.stack(attention_stats)  # [layers, (entropy, self mass), query]
                # Uniform average across layers and all unpadded query positions.
                total = total + a.attention_entropy * stats[:, 0].mean()
                detached = stats.detach()
                attn_bucket[:len(stats)] += torch.cat((detached.mean(-1), detached[:, :, a.T]), dim=1)
                total_bucket += total.detach()
        total.backward(); opt.step()
        done += 1
        bucket += loss.detach(); batches += 1
        if a.experts: aux_bucket += model.moe_aux.detach(); load_bucket += model.moe_load
        if done % a.log_every == 0 or done == 1 or done in ends or done == a.stop_after:
            mean = bucket.item()/batches
            elapsed = time.monotonic()-start_time
            extra = {} if model.inject_alpha is None else {'inject_alpha': model.inject_alpha.item()}
            if a.attention_entropy:
                avg = attn_bucket[:len(attention_stats)] / batches
                ent, diag, q0_ent, q0_diag = avg.mean(0).tolist()
                extra.update(mean_attention_entropy=ent, mean_self_mass=diag,
                             q0_entropy=q0_ent, q0_self_mass=q0_diag,
                             layer_entropy=avg[:, 0].tolist(), mean_total=total_bucket.item()/batches)
                attn_bucket.zero_(); total_bucket.zero_()
            if nextlat:
                extra.update(nextlat_h=nl_bucket[0].item()/batches, nextlat_kl=nl_bucket[1].item()/batches); nl_bucket.zero_()
            if a.experts:
                extra.update(moe_aux=aux_bucket.item()/batches,
                             moe_load=[round(v,4) for v in (load_bucket/batches).tolist()])
                aux_bucket.zero_(); load_bucket.zero_()
            emit('train',step=done,stage=stage,mean_ce=mean,lr=opt.param_groups[0]['lr'],**extra,
                 steps_per_second=batches/elapsed,
                 peak_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None)
            bucket.zero_(); batches=0; start_time=time.monotonic()
        if done in ends:
            model.eval()
            if not recursive:  # a local subtree return isn't a prefix probe
                with torch.no_grad(),precision():
                    probes = {name:first_state_probe(model,a,stage,p,device) for name,p in [('id',None),('ood',0.8)]}
                emit('probe',step=done,stage=stage,**probes)
            if a.stage_eval:
                # Full greedy autoregressive decode from symbols + q0 (no teacher states) at the end of every stage:
                # paper_acc = token before the first EOS equals q_T (final-state accuracy after generating whatever
                # trace the model emits); strict_acc = q_T immediately followed by EOS. Fixed seeds per stage/law.
                expected = a.T-stage+2 if a.curriculum in ('left', 'right') else None
                if recursive:
                    expected = len(plan) + 1  # includes EOS
                with torch.no_grad(), precision():
                    ev = {name: evaluate(model, a.n, a.T, stage, a.curriculum, device, seed=700000 + 100*stage + i,
                                         examples=a.stage_eval, batch_size=a.batch_size, p=p,
                                         expected_length=expected, recursive_positions=a.recursive_positions)
                          for i, (name, p) in enumerate([('id', None), ('ood', 0.8)])}
                emit('stage_eval', step=done, stage=stage, examples_per_distribution=a.stage_eval, **ev)
                if a.self_train:
                    # Extra fixed panels, independent of headline draws and training.
                    # Allows paired comparison of new vs inherited final errors.
                    panel = {}
                    with torch.no_grad(), precision():
                        for j, (name, p) in enumerate([('id', None), ('ood', .8)]):
                            offsets = torch.empty(a.stage_eval, dtype=torch.long, device=device)
                            score = evaluate(model, a.n, a.T, stage, 'left', device, seed=960000+j,
                                             examples=a.stage_eval, batch_size=a.batch_size, p=p,
                                             offsets=offsets)
                            assert (offsets == 0).sum().item() / a.stage_eval == score['paper_acc']
                            panel[name] = offsets.tolist()
                    emit('paired_offsets', step=done, stage=stage, **panel)
            if a.ood_diagnostics:
                from .fixed_distance import fixed_distance_probe
                from .region_probe import region_probe, drift_probe
                with torch.no_grad(), precision():
                    for family, probe, base in [('region',region_probe,1200000),
                                                ('fixed_sum',fixed_distance_probe,1300000),
                                                ('fixed_drift',drift_probe,1400000)]:
                        for result in probe(model, a.n, a.T, stage, device, a.probe_examples,
                                            a.batch_size, base + 100*stage):
                            emit('ood_diagnostic',step=done,stage=stage,family=family,measurement=result)
            model.train()
        if done % a.checkpoint_every == 0 or done in ends or done == a.stop_after: save()
    if done < a.steps:
        emit('paused',step=done); return
    model.eval()
    with torch.no_grad(), precision():
        scores = {name:evaluate(model,a.n,a.T,stage,a.curriculum,device,seed=900000+i,
                                examples=a.eval_examples,batch_size=a.batch_size,p=p,
                                recursive_positions=a.recursive_positions)
                  for i,(name,p) in enumerate([('id',None),('ood',0.8)])}
        if a.ood_diagnostics or a.bias_sweep:
            # Retain the original uniform and p=.8 test inputs; new p cells have their own
            # fixed seeds shared across training arms, independent of all training/probe RNGs.
            sweep = {'uniform':scores['id'], '0.8':scores['ood']}
            for j,p in enumerate((0.2,0.4,0.6)):
                sweep[str(p)] = evaluate(model,a.n,a.T,stage,a.curriculum,device,seed=910000+j,
                                         examples=a.eval_examples,batch_size=a.batch_size,p=p,
                                         recursive_positions=a.recursive_positions)
            emit('bias_sweep',step=done,stage=stage,examples_per_distribution=a.eval_examples,scores=sweep)
    emit('final',step=done,stage=stage,examples_per_distribution=a.eval_examples,**scores)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for name,typ,default in [('n',int,5),('T',int,15),('seed',int,42),('steps',int,50000),('width',int,512),
                             ('heads',int,128),('mlp',int,2048),('loops',int,4),('layers-per-loop',int,1),('batch-size',int,128),('lr',float,3e-4),
                             ('dropout',float,.1),('eval-examples',int,4096),('probe-examples',int,1024),
                             ('log-every',int,500),('checkpoint-every',int,5000),('stop-after',int,None)]:
        p.add_argument('--'+name,type=typ,default=default)
    p.add_argument('--self-train', action='store_true',
                   help='After true CoT, train on the previous stage’s greedy trace minus its first state.')
    p.add_argument('--train-distribution', choices=['uniform','broad'],default='uniform')
    p.add_argument('--ood-diagnostics',action='store_true',help='Measure fixed-distance, regional shifts and final bias sweep for left removal.')
    p.add_argument('--bias-sweep', action='store_true', help='Final evaluation at p=.2,.4,.6 as well as uniform and .8.')
    p.add_argument('--short-row-attention', action='store_true',
                   help='Compute causal attention explicitly for recursive training rows of length <=12 with d_head=4. No effect on evaluation.')
    p.add_argument('--attention-entropy', type=float, default=0., metavar='LAMBDA',
                   help='Add LAMBDA times entropy (nats) of mean pre-dropout attention across heads, diagonal included.')
    p.add_argument('--position-transfer', choices=['none','retained'], default='none',
                   help='Carry learned positions with surviving state tokens at a left/right stage change.')
    p.add_argument('--switch-eval', type=int, default=0,
                   help='IID greedy evaluations per side of a retained-position copy, before any new update.')
    p.add_argument('--arch', choices=['tied','untied'],default='tied')
    p.add_argument('--input-injection', choices=['none','scalar'],default='none',
                   help="scalar: each loop pass after the first reads h + alpha*x0 (one learned alpha, init 0).")
    p.add_argument('--nextlat-h', type=float, default=0.0, help='NextLat lambda_next-h (SmoothL1 next-latent loss); 0 = off.')
    p.add_argument('--nextlat-kl', type=float, default=0.0, help='NextLat lambda_KL (KL with frozen head); 0 = off.')
    p.add_argument('--nextlat-d', type=int, default=1, help='NextLat rollout horizon d.')
    p.add_argument('--nextlat-hidden', type=int, default=1024, help='Hidden width of the 3-layer latent dynamics MLP.')
    p.add_argument('--stage-eval', type=int, default=0,
                   help='If >0, full autoregressive evaluation (ID and p=0.8) on this many sequences at every stage end.')
    p.add_argument('--loop-schedule', choices=['fixed', 'progressive'], default='fixed',
                   help='progressive: left-prefix binary-tree depth for this horizon, capped at --loops')
    p.add_argument('--loop-norm', choices=['none','rms'], default='none',
                   help='rms: one shared per-token RMSNorm on the block output only when another pass follows.')
    p.add_argument('--experts', type=int, default=0,
                   help='0: dense MLP. E>=2: top-1 mixture of E experts, each the dense MLP size (same activated parameters).')
    p.add_argument('--moe-aux-coef', type=float, default=0.01, help='Switch load-balancing loss coefficient.')
    p.add_argument('--inject-alpha-decay', type=float, default=0.01,
                   help='AdamW weight decay on alpha only (all other parameters keep 0.01).')
    p.add_argument('--curriculum', choices=CURRICULA,default='left',
                   help='Recursive schedules evaluate bottom-up; recursive-left removes shortest spans first, '
                        'recursive-top-down removes one non-root node breadth-first, left to right.')
    p.add_argument('--recursive-positions', choices=('local', 'endpoint'),
                   help='Local row indices (recursive-left default), or rightmost leaf IDs and fixed q0 at T '
                        '(recursive-top-down default).')
    p.add_argument('--precision',choices=['bf16','fp32'],default='bf16'); p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--resume',action='store_true')
    return p.parse_args()

if __name__ == '__main__':
    main(parse())
