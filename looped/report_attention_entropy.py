"""Rebuild final and stage comparison tables and curves from archived greedy evaluations.

Run from repo root: python looped/report_attention_entropy.py. No model inference.
"""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'attention-entropy'
CELLS = [(n, t) for t in (15, 25) for n in (3, 5)]
ARMS = {0: 'base', .001: 'e001', .01: 'e01', .1: 'e1'}
LAWS = ('uniform', '0.2', '0.4', '0.6', '0.8')
MEASURES = ('mean_ce','mean_total','mean_attention_entropy','mean_self_mass','q0_entropy','q0_self_mass')


def write(name, data):
    with (OUT/name).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def records():
    finals, stages = [], []
    for n, T in CELLS:
        for seed in range(42,52):
            for lam, variant in ARMS.items():
                folder = OUT if lam else ROOT/'nextlat-untied4'
                f = folder/'metrics'/f'C{n}-T{T}-L4-s{seed}-V{variant}.jsonl.gz'
                with gzip.open(f,'rt') as stream:
                    rows = [json.loads(l) for l in stream]
                start, sweep, end = rows[0], rows[-2], rows[-1]
                cfg = start['config']
                assert start['unique_blocks']==start['unrolled_depth']==4 and start['done']==0
                assert (cfg['n'],cfg['T'],cfg['seed'],cfg.get('attention_entropy',0))==(n,T,seed,lam)
                assert cfg['arch']=='untied' and cfg['train_distribution']=='uniform' and cfg['curriculum']=='left'
                assert cfg.get('position_transfer','none') == 'none' and cfg.get('loop_schedule','fixed') == 'fixed'
                assert cfg['nextlat_h']==cfg['nextlat_kl']==cfg['experts']==0
                if not lam:
                    control = cfg
                else:
                    assert all(cfg[k]==v for k,v in control.items() if k!='ood_diagnostics')
                assert end['event']=='final' and end['step']==50000 and end['examples_per_distribution']==4096
                assert sweep['event']=='bias_sweep'
                scores=sweep['scores']
                assert scores['uniform']==end['id'] and scores['0.8']==end['ood']
                key={'n':n,'T':T,'lambda':lam,'seed':seed}
                se=[e for e in rows if e['event']=='stage_eval']
                windows={e['step']:e for e in rows if e['event']=='train'}
                assert [e['stage'] for e in se]==list(range(1,T+1))
                for e in se:
                    assert e['examples_per_distribution']==1024
                    tr=windows[e['step']]
                    assert e['stage']==tr['stage']
                    stages.append(dict(**key,stage=e['stage'],step=e['step'],iid=e['id']['paper_acc'],
                                       ood=e['ood']['paper_acc'],**{m:tr.get(m) for m in MEASURES},
                                       **{f'H_layer_{i+1}':v for i,v in enumerate(tr.get('layer_entropy',[None]*4))}))
                finals.append(dict(**key,**{f'{law}_{m}':scores[law][m] for law in LAWS
                                              for m in ('paper_acc','strict_acc','eos_rate')},
                                   first_below_90=next((e['stage'] for e in se if e['id']['paper_acc']<.90),None),
                                   **{m:windows[50000].get(m) for m in MEASURES}))
    return finals, stages


def tabulate(finals, stages):
    write('final.csv',finals);write('stage_eval.csv',stages)
    summary=[]
    for n,T in CELLS:
        for lam in ARMS:
            a=[r for r in finals if (r['n'],r['T'],r['lambda'])==(n,T,lam)]
            assert len(a)==10
            s={'n':n,'T':T,'lambda':lam,'runs':len(a)}
            for p in ('uniform','0.8','0.2'):
                for m in ('paper_acc','strict_acc'):
                    v=[r[f'{p}_{m}'] for r in a]
                    s[f'{p}_{m}_solved']=sum(x>.95 for x in v)
                    s[f'{p}_{m}_mean']=mean(v)
            s['joint_strict']=sum(min(r[f'{p}_strict_acc'] for p in ('uniform','0.8','0.2'))>.95 for r in a)
            s['ever_below_90']=sum(r['first_below_90'] is not None for r in a)
            for m in MEASURES:
                s[m]=mean(r[m] for r in a) if a[0][m] is not None else None
            summary.append(s)
    write('summary.csv',summary)


def plot(stages, *, attention=False):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 913" font-family="Arial,sans-serif" fill="#223145">',
         '<rect width="1260" height="913" fill="white"/>']
    def text(x,y,label,size=15,anchor='start',bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{label}</text>')
    def line(x,y,u,v,stroke='#d6dfe5',width=1,dash='none'):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    styles={0:('#424e61','7 4'),.001:('#127f69','none'),.01:('#2d65bc','none'),.1:('#c04a29','none')}
    if attention:
        del styles[0]
        text(40,40,'Attention at the initial-state query: concentration and self-attention',26,bold=True)
        text(40,70,'Mean across four layers and 10 runs · last logged training window of each stage · no baseline entropy logs',17)
        cols=[('q0_entropy','Entropy of the head average (nats)'),('q0_self_mass','Attention mass on the query itself (%)')]
    else:
        text(40,40,'Entropy of head-averaged attention: final-state accuracy after greedy generation',26,bold=True)
        text(40,70,'Four untied layers · uniform training · mean of 10 runs per curve · 1,024 sequences per law at each stage',17)
        cols=[('iid','IID · uniform'),('ood','OOD · binomial shift, p = 0.8')]
    for j,(lam,(col,dash)) in enumerate(styles.items()):
        x=42+205*j;line(x,103,x+50,103,col,3.5,dash);text(x+60,109,'CE only' if not lam else f'λ = {lam}',17)
    if not attention:
        line(860,103,910,103,'#737e8d',1.5,'2 4');text(920,109,'Chance',17)
    for i,(n,T) in enumerate(CELLS):
        y=176+172*i;w=486;h=130
        text(32,y+55,f'C{n}',22,bold=True);text(32,y+82,f'T = {T}',17)
        for j,(law,title) in enumerate(cols):
            x=158+j*560
            if not i:text(x+w/2,151,title,18,'middle',True)
            X=lambda k:x+w*(k-1)/(T-1)
            ymax=3.5 if law=='q0_entropy' else 1.
            Y=lambda a:y+h*(1-a/ymax)
            for v in (0,ymax/2,ymax):
                tick=f'{v:g}' if law=='q0_entropy' else f'{v:.0%}'
                line(x,Y(v),x+w,Y(v));text(x-8,Y(v)+4,tick,13,'end')
            if not attention:
                line(x,Y(1/n),x+w,Y(1/n),'#737e8d',1.4,'2 4')
            for k in [1,5,10,15]+([20,25] if T==25 else []):text(X(k),y+h+21,str(k),13,'middle')
            for lam in reversed(styles):
                subset=[r for r in stages if (r['n'],r['T'],r['lambda'])==(n,T,lam)]
                pts=[]
                for k in range(1,T+1):
                    vals=[r[law] for r in subset if r['stage']==k]; assert len(vals)==10
                    pts.append(f'{X(k):.2f},{Y(mean(vals)):.2f}')
                col,dash=styles[lam]
                svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    text(682,895,'Left-removal stage (1 = full trace, last = direct answer)',17,'middle')
    if not attention:
        text(40,149,'Accuracy (%)',15)
    svg.append('</svg>')
    (OUT / ('attention.svg' if attention else 'curves.svg')).write_text('\n'.join(svg))


if __name__=='__main__':
    finals,stages=records()
    tabulate(finals,stages)
    plot(stages)
    plot(stages, attention=True)
