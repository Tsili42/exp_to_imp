"""Rebuild progressive vs fixed-depth tables and curves from archived metrics (stdlib only)."""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'progressive-left'
ARMS = {'fixed': ROOT / 'seeds10-stage-eval', 'progressive': OUT}
CELLS = [(n, T) for T in (15, 25) for n in (3, 5)]


def write_csv(filename, rows):
    with (OUT / filename).open('w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def extract():
    stages, finals = [], []
    for n, T in CELLS:
        for seed in range(42, 52):
            for arm, root in ARMS.items():
                src = root / 'metrics' / f'C{n}-T{T}-L4-s{seed}.jsonl.gz'
                with gzip.open(src, 'rt') as f:
                    rows = [json.loads(line) for line in f]
                cfg = rows[0]['config']
                assert (cfg['n'], cfg['T'], cfg['seed']) == (n, T, seed)
                assert (cfg['arch'], cfg['loops'], cfg['layers_per_loop'], cfg['steps']) == ('tied', 4, 1, 50000)
                assert cfg.get('loop_schedule', 'fixed') == arm and rows[0]['done'] == 0
                assert cfg.get('nextlat_h', 0) == cfg.get('nextlat_kl', 0) == 0
                if arm == 'fixed':
                    control = cfg
                else:
                    assert all(cfg[k] == v for k, v in control.items())
                tag = dict(arm=arm, n=n, T=T, seed=seed)
                ev = [e for e in rows if e['event'] == 'stage_eval']
                assert [e['stage'] for e in ev] == list(range(1, T+1))
                for e in ev:
                    assert e['examples_per_distribution'] == 1024
                    stages.append(dict(**tag, stage=e['stage'], updates=e['step'], passes=e.get('active_loops', 4),
                                       iid=e['id']['paper_acc'], ood=e['ood']['paper_acc']))
                end = rows[-1]
                assert end['event'] == 'final' and end['step'] == 50000 and end['examples_per_distribution'] == 4096
                scores = next(r['scores'] for r in rows if r['event'] == 'bias_sweep')
                assert scores['uniform'] == end['id'] and scores['0.8'] == end['ood']
                finals.append(dict(**tag, iid=end['id']['paper_acc'], ood=end['ood']['paper_acc'],
                                   strict_iid=end['id']['strict_acc'], strict_ood=end['ood']['strict_acc'],
                                   **{f'strict_{p}': scores[p]['strict_acc'] for p in ('0.2','0.4','0.6')},
                                   first_iid_below_90=next((e['stage'] for e in ev if e['id']['paper_acc'] < .9), None)))
    write_csv('stage_eval.csv', stages)
    write_csv('final.csv', finals)
    summary = []
    for n, T in CELLS:
        for arm in ARMS:
            a = [r for r in finals if (r['n'], r['T'], r['arm']) == (n, T, arm)]
            rec = dict(n=n, T=T, arm=arm, runs=len(a))
            for key in ['iid', 'ood', 'strict_iid', 'strict_ood']:
                rec[key+'_solved'] = sum(r[key] > .95 for r in a)
                rec[key+'_mean'] = mean(r[key] for r in a)
            rec['both_solved'] = sum(min(r['iid'],r['ood']) > .95 for r in a)
            rec['ever_below_90'] = sum(r['first_iid_below_90'] is not None for r in a)
            summary.append(rec)
    write_csv('summary.csv', summary)
    return stages


def plot(stages):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 785" font-family="Arial,sans-serif" fill="#172f43">',
           '<rect width="100%" height="100%" fill="white"/>']
    def text(x,y,s,size=14,anchor='start',weight='normal'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')
    def line(x,y,x1,y1,col,w=1,dash=''):
        out.append(f'<path d="M{x},{y} L{x1},{y1}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    colors = {'fixed':'#4a627c', 'progressive':'#007b66'}
    text(42,38,'Final-state accuracy after autoregressive generation',25,weight='bold')
    text(42,64,'Left removal · mean of 10 runs · 1,024 sequences per distribution at each stage end · 50,000 updates per run',16)
    for x,arm,label in [(42,'fixed','Fixed: 4 passes'),(250,'progressive','Progressive: 1 → 4 passes')]:
        line(x,95,x+34,95,colors[arm],3.5,'8 4' if arm=='fixed' else '')
        text(x+42,100,label,16)
    line(565,95,603,95,'#738294',1.5,'2 4'); text(612,100,'Chance',16)
    text(700,100,'Shading marks 1, 2, 3 and 4 passes (light to dark).',16)
    for j,(n,T) in enumerate(CELLS):
        y=164+148*j
        for i,law in enumerate(('iid','ood')):
            x=151+i*525; w=455; h=114
            if j==0: text(x,137,'IID · uniform' if i==0 else 'OOD · binomial shift, p = 0.8',19,weight='bold')
            if i==0:
                text(34,y+46,f'C{n}',23,weight='bold'); text(34,y+70,f'T = {T}',16)
            group = [r for r in stages if (r['n'], r['T']) == (n,T)]
            X=lambda k: x+w*(k-.5)/T
            Y=lambda a: y+h*(1-a)
            for k in range(1,T+1):
                depth=next(r['passes'] for r in group if r['stage']==k and r['arm']=='progressive')
                color=['#fafbfd','#eef5f4','#e4f1ef','#d7ebe7'][depth-1]
                out.append(f'<rect x="{X(k-.5)}" y="{y}" width="{w/T+.3}" height="{h}" fill="{color}"/>')
            for val in (0,.5,1):
                line(x,Y(val),x+w,Y(val),'#ced9de'); text(x-7,Y(val)+5,f'{val:.0%}',13,'end')
            line(x,Y(1/n),x+w,Y(1/n),'#738294',1.4,'2 4')
            for k in [1,5,10,15]+([20,25] if T==25 else []): text(X(k),y+h+18,str(k),13,'middle')
            for arm in ARMS:
                pts=[]
                for k in range(1,T+1):
                    vals=[r[law] for r in group if r['arm']==arm and r['stage']==k]
                    assert len(vals)==10
                    pts.append(f'{X(k):.2f},{Y(mean(vals)):.2f}')
                dash='8 4' if arm=='fixed' else 'none'
                out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[arm]}" stroke-width="3" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    text(642,770,'Curriculum stage (first retained state index)',16,'middle')
    out.append('</svg>')
    (OUT/'curves.svg').write_text('\n'.join(out))


if __name__ == '__main__':
    plot(extract())
