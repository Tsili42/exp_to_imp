"""Build tables and final-state plots from archived greedy evaluations, no inference.

From the repo root: python looped/report_position_transfer.py
"""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'position-transfer'
CELLS = [(n, T) for T in (15, 25) for n in (3, 5)]
LAWS = ('uniform', '0.2', '0.4', '0.6', '0.8')
SIDES = ('left', 'right')
ARMS = ('plain', 'transfer')


def write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def archive(n, T, seed, side, arm):
    if side == 'left' and arm == 'plain':
        folder, variant = 'nextlat-untied4', 'base'
    else:
        folder, variant = OUT.name, side + ('move' if arm=='transfer' else 'base')
    return ROOT/folder/'metrics'/f'C{n}-T{T}-L4-s{seed}-V{variant}.jsonl.gz'


def read():
    finals, stages, switches = [], [], []
    for n, T in CELLS:
        for seed in range(42, 52):
            common = None
            for side in SIDES:
                for arm in ARMS:
                    with gzip.open(archive(n,T,seed,side,arm), 'rt') as f:
                        rows = [json.loads(line) for line in f]
                    setup = rows[0]; cfg = setup['config']; end = rows[-1]
                    assert setup['done'] == 0 and setup['unique_blocks'] == setup['unrolled_depth'] == 4
                    assert (cfg['n'],cfg['T'],cfg['seed'],cfg['curriculum']) == (n,T,seed,side)
                    assert cfg.get('position_transfer', 'none') == ('retained' if arm=='transfer' else 'none')
                    assert cfg['arch'] == 'untied' and cfg['train_distribution']=='uniform'
                    assert cfg['nextlat_h'] == cfg['nextlat_kl'] == cfg['experts'] == 0
                    spec = {k: v for k,v in cfg.items() if k not in ('position_transfer','switch_eval','bias_sweep',
                                                                   'ood_diagnostics','curriculum','loop_schedule')}
                    if common is None:
                        common = spec
                    assert spec == common and cfg.get('loop_schedule','fixed') == 'fixed'
                    assert end['event'] == 'final' and end['step'] == 50000 and end['examples_per_distribution'] == 4096
                    assert rows[-2]['event'] == 'bias_sweep'
                    scores = rows[-2]['scores']
                    assert scores['uniform'] == end['id'] and scores['0.8'] == end['ood']
                    key = dict(n=n, T=T, curriculum=side, arm=arm, seed=seed)
                    ev = [r for r in rows if r['event']=='stage_eval']
                    assert [r['stage'] for r in ev] == list(range(1,T+1))
                    for r in ev:
                        assert r['examples_per_distribution'] == 1024
                        stages.append(dict(**key, stage=r['stage'], step=r['step'], iid=r['id']['paper_acc'],
                                           ood=r['ood']['paper_acc'], iid_length_rate=r['id'].get('length_rate'),
                                           iid_length_and_final=r['id'].get('length_and_final_acc')))
                    sw = [r for r in rows if r['event']=='position_transfer']
                    assert len(sw) == (T-1 if arm=='transfer' else 0)
                    for r in sw:
                        k = r['stage']; last = 2*T-k+1
                        assert (r['first_dest'],r['last_dest']) == (T+1 if side=='left' else last, last)
                        switches.append(dict(**key, stage=k, step=r['step'], expected_length=T-k+2,
                            **{f'{phase}_{metric}':r[phase][metric] for phase in ('before','after')
                               for metric in ('length_rate','length_and_final_acc','paper_acc','mean_emitted_length')}))
                    finals.append(dict(**key, **{f'{law}_{metric}':scores[law][metric] for law in LAWS
                                                 for metric in ('paper_acc','strict_acc','eos_rate')},
                                       first_below_90=next((e['stage'] for e in ev if e['id']['paper_acc']<.90), None)))
    return finals, stages, switches


def tabulate(finals, stages, switches):
    write('final.csv',finals); write('stage_eval.csv',stages); write('switch_eval.csv',switches)
    table = []
    for n,T in CELLS:
        for side in SIDES:
            for arm in ARMS:
                f = [r for r in finals if (r['n'],r['T'],r['curriculum'],r['arm'])==(n,T,side,arm)]
                assert len(f)==10
                s = dict(n=n,T=T,curriculum=side,arm=arm,runs=len(f))
                for law in ('uniform','0.8','0.2'):
                    for m in ('paper_acc','strict_acc'):
                        values = [r[f'{law}_{m}'] for r in f]
                        s[f'{law}_{m}_solved'] = sum(x>.95 for x in values)
                        s[f'{law}_{m}_mean'] = mean(values)
                s['joint_strict'] = sum(min(r[f'{p}_strict_acc'] for p in ('uniform','0.8','0.2'))>.95 for r in f)
                s['ever_below_90'] = sum(r['first_below_90'] is not None for r in f)
                table.append(s)
    write('summary.csv',table)
    switch_table = []
    for n,T in CELLS:
        for side in SIDES:
            a = [r for r in switches if (r['n'],r['T'],r['curriculum']) == (n,T,side)]
            assert len(a)==10*(T-1)
            switch_table.append(dict(n=n,T=T,curriculum=side,transitions=len(a),
                                **{k:mean(r[k] for r in a) for k in a[0] if k.startswith(('before_', 'after_'))}))
    write('switch_summary.csv',switch_table)


def plot(stages):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 816" font-family="Arial, sans-serif" fill="#182e42">',
         '<rect width="1400" height="816" fill="white"/>']
    def text(x,y,label,size=15,anchor='start',bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{label}</text>')
    def line(x,y,u,v,stroke='#d6dfe5',width=1,dash='none'):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    text(34,38,'Does transferring position embeddings preserve final-state accuracy?',26,bold=True)
    text(34,66,'Four untied layers  ·  Mean of 10 runs per panel  ·  Full greedy generation on 1,024 sequences per law at each stage end',17)
    styles={'plain':('#58647c','8 5'),'transfer':('#007768','none')}
    for x,arm,label in [(36,'plain','Original'),(194,'transfer','Retained positions')]:
        col,dash=styles[arm]; line(x,96,x+42,96,col,3,dash); text(x+50,101,label,16)
    line(448,96,492,96,'#7b8793',1.6,'2 4'); text(502,101,'Chance',16)
    for i,(n,T) in enumerate(CELLS):
        y=177+149*i; w=280; h=107
        text(34,y+43,'C'+str(n),20,bold=True); text(34,y+68,'T = '+str(T),16)
        for j,(side,law) in enumerate((s,l) for s in SIDES for l in ('iid','ood')):
            x=144+j*314
            if i==0:
                text(x+w/2,148,side.capitalize()+' removal  /  '+('IID' if law=='iid' else 'OOD, p = .8'),17,'middle',True)
            X=lambda k:x+w*(k-1)/(T-1)
            Y=lambda a:y+h*(1-a)
            for v in (0,.5,1):
                line(x,Y(v),x+w,Y(v))
                if j==0:text(x-8,Y(v)+5,f'{v:.0%}',13,'end')
            line(x,Y(1/n),x+w,Y(1/n),'#7b8793',1.5,'2 4')
            for k in [1,5,10,15]+([20,25] if T==25 else []):text(X(k),y+h+20,str(k),13,'middle')
            for arm in ARMS:
                subset=[r for r in stages if (r['n'],r['T'],r['curriculum'],r['arm'])==(n,T,side,arm)]
                points=[]
                for k in range(1,T+1):
                    vals=[r[law] for r in subset if r['stage']==k]; assert len(vals)==10
                    points.append(f'{X(k):.2f},{Y(mean(vals)):.2f}')
                col,dash=styles[arm]
                svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    text(740,794,'Curriculum stage (1 = full trace; last = direct answer)',16,'middle')
    svg.append('</svg>'); (OUT/'curves.svg').write_text('\n'.join(svg))


if __name__=='__main__':
    finals, stages, switches = read()
    tabulate(finals, stages, switches)
    plot(stages)
