"""Create CSVs and figures from the tied attention-entropy archives; no inference.

From a checkout with the experiment archives: python looped/report_tied_attention_entropy.py
"""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'tied-attention-entropy'
CELLS = [(n, t) for t in (15, 25) for n in (3, 5)]
ARMS = {0: ROOT / 'seeds10-stage-eval', .01: OUT}
DEPTHS = (4, 10, 25)
LAWS = ('uniform', '0.2', '0.4', '0.6', '0.8')
MEASURES = ('mean_ce','mean_total','mean_attention_entropy','mean_self_mass','q0_entropy','q0_self_mass')


def write(name, data):
    with (OUT/name).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def records():
    finals, stages, passes = [], [], []
    for n, T in CELLS:
        for L in DEPTHS:
            for seed in range(42, 52):
                for lam, folder in ARMS.items():
                    f = folder/'metrics'/f'C{n}-T{T}-L{L}-s{seed}.jsonl.gz'
                    with gzip.open(f,'rt') as stream:
                        rows = [json.loads(l) for l in stream]
                    start, sweep, end = rows[0], rows[-2], rows[-1]
                    cfg = start['config']
                    assert start['unique_blocks']==1 and start['unrolled_depth']==L and start['done']==0
                    assert (cfg['n'],cfg['T'],cfg['loops'],cfg['seed'],cfg.get('attention_entropy',0))==(n,T,L,seed,lam)
                    assert cfg['arch']=='tied' and cfg['train_distribution']=='uniform' and cfg['curriculum']=='left'
                    assert cfg.get('position_transfer','none')=='none' and cfg.get('loop_schedule','fixed')=='fixed'
                    assert cfg.get('nextlat_h',0)==cfg.get('nextlat_kl',0)==cfg['experts']==0
                    if not lam:
                        control = cfg
                    else:
                        assert all(cfg[k]==v for k,v in control.items() if k!='ood_diagnostics')
                        assert all(r['active_loops']==L for r in rows)
                    assert end['event']=='final' and end['step']==50000 and end['examples_per_distribution']==4096
                    assert sweep['event']=='bias_sweep'
                    scores=sweep['scores']
                    assert scores['uniform']==end['id'] and scores['0.8']==end['ood']
                    key={'n':n,'T':T,'passes':L,'lambda':lam,'seed':seed}
                    se=[e for e in rows if e['event']=='stage_eval']
                    windows={e['step']:e for e in rows if e['event']=='train'}
                    assert [e['stage'] for e in se]==list(range(1,T+1))
                    for e in se:
                        assert e['examples_per_distribution']==1024
                        tr=windows[e['step']]
                        assert tr['stage']==e['stage']
                        stages.append(dict(**key, stage=e['stage'],step=e['step'],iid=e['id']['paper_acc'],
                                           ood=e['ood']['paper_acc'],**{m:tr.get(m) for m in MEASURES}))
                        if lam:
                            assert len(tr['layer_entropy'])==L
                            for depth, h in enumerate(tr['layer_entropy'],1):
                                passes.append(dict(**key, stage=e['stage'], step=e['step'], application=depth, entropy=h))
                    finals.append(dict(**key,**{f'{law}_{m}':scores[law][m] for law in LAWS
                                                  for m in ('paper_acc','strict_acc','eos_rate')},
                                       first_below_90=next((e['stage'] for e in se if e['id']['paper_acc']<.9),None),
                                       **{m:windows[50000].get(m) for m in MEASURES}))
    return finals, stages, passes


def tabulate(finals, stages, passes):
    write('final.csv',finals);write('stage_eval.csv',stages);write('pass_entropy.csv',passes)
    summary=[]
    for n,T in CELLS:
        for L in DEPTHS:
            for lam in ARMS:
                a=[r for r in finals if (r['n'],r['T'],r['passes'],r['lambda'])==(n,T,L,lam)]
                assert len(a)==10
                s={'n':n,'T':T,'passes':L,'lambda':lam,'runs':len(a)}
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
    pooled=[]
    for T in (15,25):
        for L in DEPTHS:
            for lam in ARMS:
                a=[r for r in finals if (r['T'],r['passes'],r['lambda'])==(T,L,lam)]
                assert len(a)==20
                sol=[r for r in a if r['uniform_strict_acc']>.95]
                s={'T':T,'passes':L,'lambda':lam,'runs':len(a),'iid_success':len(sol)}
                for p in LAWS:
                    s[f'{p}_mean_paper']=mean(r[f'{p}_paper_acc'] for r in a)
                    if p!='uniform':
                        s[f'{p}_success']=sum(r[f'{p}_strict_acc']>.95 for r in a)
                        s[f'{p}_and_iid_success']=sum(r[f'{p}_strict_acc']>.95 for r in sol)
                        s[f'{p}_mean_paper_given_iid_success']=mean(r[f'{p}_paper_acc'] for r in sol) if sol else None
                s['joint_strict']=sum(min(r['0.8_strict_acc'],r['0.2_strict_acc'])>.95 for r in sol)
                pooled.append(s)
    write('by_depth.csv',pooled)


def plot(stages, mode):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 902" font-family="Arial,sans-serif" fill="#223145">',
         '<rect width="1400" height="902" fill="white"/>']
    def text(x,y,label,size=15,anchor='start',bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{label}</text>')
    def line(x,y,u,v,stroke='#d6dfe5',width=1,dash='none'):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    if mode=='curves':
        title='Final-state accuracy after autoregressive generation (%)'
        subtitle='One shared block · uniform training · mean of 10 runs per curve · 1,024 test examples per law at each stage end'
        styles=[(0,'iid','#155f87','7 4','CE, IID'),(.01,'iid','#155f87','none','λ=.01, IID'),(0,'ood','#b34e29','7 4','CE, p=.8'),(.01,'ood','#b34e29','none','λ=.01, p=.8')]
        ymax=1.
    else:
        title='Head-averaged attention entropy (nats)'
        subtitle='λ=.01 · mean of 10 runs per curve · last training window at each stage · the unregularized controls did not log entropy'
        styles=[(.01,'mean_attention_entropy','#4a617a','none','All queries'),(.01,'q0_entropy','#007768','none','Initial-state query (q₀)')]
        # Plot the stage means, not the single-row upper bound log(2T+1).
        ymax=.4
        for n,T in CELLS:
            for depth in DEPTHS:
                sub=[r for r in stages if (r['n'],r['T'],r['passes'],r['lambda'])==(n,T,depth,.01)]
                for k in range(1,T+1):
                    for field in ('mean_attention_entropy','q0_entropy'):
                        value=mean(r[field] for r in sub if r['stage']==k)
                        while ymax<value: ymax+=.1
    text(38,38,title,26,bold=True);text(38,68,subtitle,17)
    for j,(_,_,col,dash,label) in enumerate(styles):
        x=42+245*j;line(x,101,x+50,101,col,3.5,dash);text(x+60,107,label,17)
    if mode=='curves':
        line(1028,101,1078,101,'#737e8d',1.6,'2 4');text(1088,107,'Chance',17)
    for i,(n,T) in enumerate(CELLS):
        y=174+171*i;w=358;h=128
        text(28,y+54,f'C{n}',22,bold=True);text(28,y+80,f'T = {T}',17)
        for j,L in enumerate(DEPTHS):
            x=149+j*420
            if not i:text(x+w/2,149,f'{L} passes',18,'middle',True)
            X=lambda k:x+w*(k-1)/(T-1)
            Y=lambda a:y+h*(1-a/ymax)
            for v in (0,ymax/2,ymax):
                tick=f'{v:g}' if mode!='curves' else f'{v:.0%}'
                line(x,Y(v),x+w,Y(v));text(x-8,Y(v)+4,tick,13,'end')
            if mode=='curves':line(x,Y(1/n),x+w,Y(1/n),'#737e8d',1.4,'2 4')
            for k in [1,5,10,15]+([20,25] if T==25 else []):text(X(k),y+h+20,str(k),13,'middle')
            for lam,law,col,dash,_ in sorted(styles,key=lambda z:-z[0]):
                sub=[r for r in stages if (r['n'],r['T'],r['passes'],r['lambda'])==(n,T,L,lam)]
                pts=[]
                for k in range(1,T+1):
                    values=[r[law] for r in sub if r['stage']==k];assert len(values)==10
                    pts.append(f'{X(k):.2f},{Y(mean(values)):.2f}')
                svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.8" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    text(748,885,'Left-removal stage (1 = full trace, last = direct answer)',17,'middle')
    svg.append('</svg>');(OUT/f'{mode}.svg').write_text('\n'.join(svg))


if __name__=='__main__':
    finals,stages,passes=records()
    tabulate(finals,stages,passes)
    plot(stages,'curves'); plot(stages,'attention')
