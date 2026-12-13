"""Build separate C3 and C5 summaries/interactive views; standard library, no model needed.

From the checkout root after downloading the archives: python looped/report_recursive_left.py
Add --with-top-down for all three curricula and separate recursive-top-down output.
"""
import argparse
import base64
import csv
import gzip
import json
import math
import struct
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results'
SEEDS = tuple(range(42, 52))
MODELS = ('U4', 'L4', 'L10', 'L25')
LAWS = ('uniform', '0.8', '0.2', '0.4', '0.6')


def source(n, T, model, seed, name):
    if name != 'left':
        return ROOT/name/'metrics'/f'C{n}-T{T}-{model}-s{seed}.jsonl.gz'
    if model == 'U4':
        return ROOT/'nextlat-untied4'/'metrics'/f'C{n}-T{T}-L4-s{seed}-Vbase.jsonl.gz'
    return ROOT/'seeds10-stage-eval'/'metrics'/f'C{n}-T{T}-{model}-s{seed}.jsonl.gz'


def write(path, records):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def compact_loss(values):
    # Portable graphical representation: log10 CE in thousandths, little-endian int16.
    # Store the original values in the source archives, never use rounded values for tables.
    codes = [-32768 if x == 0 else round(1000 * math.log10(x)) for x in values]
    return base64.b64encode(struct.pack(f'<{len(codes)}h', *codes)).decode('ascii')


def collect(n, T, model, name, packed, finals, stages):
    recursive = name != 'left'
    top = name == 'recursive-top-down'
    arch = 'untied' if model == 'U4' else 'tied'
    depth = int(model[1:])
    pos = 'endpoint' if top else ('local' if recursive else 'dense')
    common = dict(n=n, T=T, model=model, curriculum=name, positions=pos)
    nstage = T - int(recursive)
    stage_n = 4096 if recursive else 1024
    group = []
    view = {'traces': [], 'evalN': stage_n}
    for seed in SEEDS:
        key = dict(**common, seed=seed)
        with gzip.open(source(n,T,model,seed,name), 'rt') as f:
            log = [json.loads(line) for line in f]
        setup, sweep, final = log[0], log[-2], log[-1]
        cfg = setup['config']
        assert (cfg['n'], cfg['T'], cfg['seed'], cfg['arch'], cfg['loops']) == (n,T,seed,arch,depth)
        assert setup['unique_blocks'] == (4 if arch == 'untied' else 1) and setup['unrolled_depth'] == depth
        assert cfg['curriculum'] == name and cfg['train_distribution'] == 'uniform' and cfg['dropout'] == .1
        assert cfg['batch_size'] == 128 and cfg['lr'] == .0003 and cfg['width'] == 512 and cfg['heads'] == 128
        assert cfg.get('loop_schedule', 'fixed') == 'fixed' and cfg.get('position_transfer','none') == 'none'
        assert cfg.get('attention_entropy',0) == cfg.get('nextlat_h',0) == cfg.get('nextlat_kl',0) == cfg['experts'] == 0
        assert cfg['loop_norm'] == cfg['input_injection'] == 'none'
        assert final['event'] == 'final' and final['step'] == cfg['steps'] == 50000 and final['stage'] == nstage
        assert sweep['event'] == 'bias_sweep' and sweep['examples_per_distribution'] == final['examples_per_distribution'] == 4096
        scores = sweep['scores']
        assert set(scores) == set(LAWS) and scores['uniform'] == final['id'] and scores['0.8'] == final['ood']
        starts = [r for r in log if r['event'] == 'stage']
        ev = [r for r in log if r['event'] == 'stage_eval']
        tr = [r for r in log if r['event'] == 'train']
        assert [r['stage'] for r in starts] == [r['stage'] for r in ev] == list(range(1,nstage+1))
        assert [r['step'] for r in starts] == [0] + [r['step'] for r in ev[:-1]]
        assert all(r['examples_per_distribution'] == stage_n for r in ev)
        assert all(math.isfinite(r['mean_ce']) and r['mean_ce']>=0 for r in tr)
        if top:
            assert [s['root_operands'] for s in starts] == list(range(2, T+1))
            for s in starts:
                plan = s['frames']
                assert all(len(f['args']) == 2 for f in plan[:-1])
                endpoints = list(range(T)) + [f['stop']-1 for f in plan]
                assert s['prompt_position_ids'] == [[endpoints[i] for i in f['args']]+[T] for f in plan]
        if recursive:
            assert cfg.get('recursive_positions','local') == pos
            assert setup['stage_passes'] == [depth] * nstage
            assert [r['explicit_states'] for r in starts] == list(range(T-1,0,-1))
            assert starts[-1]['frames'] == [dict(start=0,stop=T,args=list(range(T)))]
            assert all(r[law]['strict_acc']==0 and r[law]['recursive_strict_acc']==r[law]['length_and_final_acc']
                       for r in ev[:-1] for law in ('id','ood'))
        losses = {r['step']: r['mean_ce'] for r in tr}
        points = []
        for st,e in zip(starts,ev):
            k,step = e['stage'],e['step']
            frames = st.get('frames')
            if frames:
                root = frames[-1]['args']
                raw = sum(j < T for j in root)
                max_args = max(len(f['args']) for f in frames)
                num = len(frames)
                calls = len(root)-raw
            else:
                num = T-k+1
                raw = max_args = calls = None
            width = max(len(f['args'])+1+int(j==len(frames)-1) for j,f in enumerate(frames)) if frames else T+1+num
            kernel = 'short' if cfg.get('short_row_attention',False) and width<=12 else 'sdpa'
            # Top-down runs binary child rows separately; the root alone grows in width.
            if top and num > 1 and kernel == 'sdpa' and cfg['short_row_attention']:
                kernel = 'short children / sdpa root'
            query_id = st['prompt_position_ids'][-1][-1] if top else (len(root) if frames else None)
            stages.append(dict(**key,stage=k,step=step,examples_per_law=stage_n,explicit_returns=num,
                               root_symbols=raw,root_child_returns=calls,root_query_position=query_id,
                               max_args=max_args,training_width=width,training_kernel=kernel,
                               end_window_ce=losses[step],iid=e['id']['paper_acc'],p8=e['ood']['paper_acc'],
                               # Some historical left controls predate separate length logging.
                               iid_length_and_final=e['id'].get('length_and_final_acc'),p8_length_and_final=e['ood'].get('length_and_final_acc'),
                               mean_length_iid=e['id']['mean_emitted_length'],mean_length_p8=e['ood']['mean_emitted_length']))
            # The root sees individual symbols or a single generated return per surviving child.
            # Store the exact one-based span labels so the figure can show any contraction.
            operands = []
            if frames:
                for col in root:
                    if col < T:
                        operands.append([col+1,col+1])
                    else:
                        child=frames[col-T]
                        operands.append([child['start']+1,child['stop']])
                assert [i for a,b in operands for i in range(a,b+1)] == list(range(1,T+1))
            points.append([step,num,raw,calls,max_args,operands])
        axis = {'stages':points,'steps':list(losses)}
        if not view['traces']:
            view.update(axis)
        assert axis == {k:view[k] for k in axis}
        view['traces'].append(dict(seed=seed, iid=[round(r['id']['paper_acc']*stage_n) for r in ev],
                                   p8=[round(r['ood']['paper_acc']*stage_n) for r in ev],
                                   loss=compact_loss(losses.values())))
        run = dict(**key, **{f'{law}_{m}':scores[law][m] for law in LAWS for m in ('paper_acc','strict_acc','eos_rate')},
                   first_stage_under_90=next((e['stage'] for e in ev if e['id']['paper_acc']<.90),None),
                   stage1_iid=ev[0]['id']['paper_acc'],stage1_p8=ev[0]['ood']['paper_acc'],
                   penultimate_iid=ev[-2]['id']['paper_acc'],penultimate_p8=ev[-2]['ood']['paper_acc'],
                   final_stage_iid=ev[-1]['id']['paper_acc'],final_stage_p8=ev[-1]['ood']['paper_acc'])
        finals.append(run)
        group.append(run)
    summary = dict(**common,runs=len(group))
    for law in LAWS:
        for m in ('paper_acc','strict_acc'):
            a=[r[f'{law}_{m}'] for r in group]
            summary[f'{law}_{m}_solved'] = sum(v>.95 for v in a)
            summary[f'{law}_{m}_mean'] = mean(a)
    solved = [r for r in group if r['uniform_strict_acc']>.95]
    summary['iid_and_p8'] = sum(r['0.8_strict_acc']>.95 for r in solved)
    summary['joint'] = sum(min(r['0.8_strict_acc'],r['0.2_strict_acc'])>.95 for r in solved)
    summary['mean_p8_given_iid_success'] = mean(r['0.8_paper_acc'] for r in solved) if solved else None
    for field in ('stage1_iid','stage1_p8','penultimate_iid','penultimate_p8','final_stage_iid','final_stage_p8'):
        summary[field+'_solved'] = sum(r[field]>.95 for r in group)
        summary[field+'_mean'] = mean(r[field] for r in group)
    view['final'] = [summary[f'{p}_strict_acc_solved'] for p in LAWS[:3]] + [summary['joint']]
    view['means'] = [round(100*summary[f'{p}_paper_acc_mean'],2) for p in LAWS[:3]]
    packed[f'{T}-{model}-{name}'] = view
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-top-down', action='store_true', help='Include endpoint breadth-first runs and both historical controls')
    args = parser.parse_args()
    names = ['left','recursive-left']
    if args.with_top_down:
        names.append('recursive-top-down')
    out = ROOT/names[-1]
    for n in (3,5):
        packed,summary,finals,stages = {},[],[],[]
        for T in (15,25):
            for model in MODELS:
                for name in names:
                    summary.append(collect(n,T,model,name,packed,finals,stages))
        assert len(finals)==80*len(names) and len(stages)==1600+1520*(len(names)-1)
        write(out/f'C{n}-summary.csv',summary)
        write(out/f'C{n}-final.csv',finals)
        write(out/f'C{n}-stages.csv',stages)
        grouped = {}
        for s in stages:
            group = tuple(s[k] for k in ('n','T','model','curriculum','stage'))
            grouped.setdefault(group,[]).append(s)
        curves = []
        for g in grouped.values():
            assert len(g)==10 and {r['seed'] for r in g}==set(SEEDS)
            r={k:v for k,v in g[0].items() if k not in ('seed','end_window_ce','iid','p8','iid_length_and_final',
                                                         'p8_length_and_final','mean_length_iid','mean_length_p8')}
            r['runs']=len(g)
            for law in ('iid','p8'):
                r[law+'_mean']=mean(x[law] for x in g)
                r[law+'_solved']=sum(x[law]>.95 for x in g)
            r['median_end_window_ce']=median(x['end_window_ce'] for x in g)
            curves.append(r)
        write(out/f'C{n}-stage-means.csv',curves)
        (out/f'C{n}-curves.html').write_text(render(n,packed))


def render(n, packed):
    template=(HERE/'recursive_curves.html').read_text()
    return template.replace('@@N@@',str(n)).replace('@@DATA@@',json.dumps(packed,separators=(',',':')))


if __name__ == '__main__':
    main()
