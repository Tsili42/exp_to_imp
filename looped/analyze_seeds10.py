"""Aggregate 10-seed uniform-training grid: C3/C5 x T15/T25 x 4/10/25 passes.
T25 seeds 42-44 come from the earlier OOD studies' uniform arms (same code path for training)."""
import csv, json, math, sys
from pathlib import Path
from statistics import mean, stdev

R = Path('/tmp/lor-loop5/seeds10/retrieved'); RES = Path('/tmp/lor-loop5/src/looped/results')
LAWS = ['uniform', '0.2', '0.4', '0.6', '0.8']
rows = []
for f in sorted(R.glob('*/metrics.jsonl')):
    ev = [json.loads(l) for l in f.read_text().splitlines()]
    cfg = ev[0]['config']; sw = [e for e in ev if e['event'] == 'bias_sweep'][-1]['scores']
    assert ev[-1]['event'] == 'final' and ev[-1]['step'] == 50000 and cfg['train_distribution'] == 'uniform'
    rows.append(dict(n=cfg['n'], T=cfg['T'], L=cfg['loops'], seed=cfg['seed'], src='seeds10',
                     **{k: sw[k]['strict_acc'] for k in LAWS}))
for d, L in [('ood-breadth-t25', 4), ('ood-breadth-t25-10', 10), ('ood-breadth-t25-25', 25)]:
    F = {}
    for r in csv.DictReader(open(RES / d / 'final.csv')):
        if r['arm'] == 'uniform':
            F.setdefault((int(r['n']), int(r['seed'])), {})[r['law']] = float(r['strict_acc'])
    for (n, s), v in F.items():
        rows.append(dict(n=n, T=25, L=L, seed=s, src=d, **{k: v[k] for k in LAWS}))
key = lambda r: (r['n'], r['T'], r['L'], r['seed'])
assert len({key(r) for r in rows}) == len(rows), 'duplicate run'
out = Path('/tmp/lor-loop5/seeds10/report'); out.mkdir(exist_ok=True)
with open(out / 'runs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, ['n', 'T', 'L', 'seed', 'src'] + LAWS); w.writeheader()
    [w.writerow(r) for r in sorted(rows, key=key)]


def wilson(k, m, z=1.96):
    if not m: return (float('nan'),) * 2
    p = k / m; c = (p + z * z / 2 / m) / (1 + z * z / m); h = z * math.sqrt(p * (1 - p) / m + z * z / 4 / m / m) / (1 + z * z / m)
    return max(0, c - h), min(1, c + h)


summary = []
print('n T L  N | ID>95 [95%CI] | p.8>95 | p.2&p.8>95 | ID>95 & p.8>95 among ID-solved | mean ID | mean p.8 | mean p.2')
for g in sorted({(r['n'], r['T'], r['L']) for r in rows}):
    v = [r for r in rows if (r['n'], r['T'], r['L']) == g]; m = len(v)
    idok = [r for r in v if r['uniform'] > .95]; p8 = sum(r['0.8'] > .95 for r in v)
    both = sum(r['0.8'] > .95 and r['0.2'] > .95 for r in v)
    lo, hi = wilson(len(idok), m)
    s = dict(n=g[0], T=g[1], L=g[2], runs=m, id_success=len(idok), id_ci=f'{lo:.2f}-{hi:.2f}', p8_success=p8,
             extremes_success=both, p8_given_id=f'{sum(r["0.8"] > .95 for r in idok)}/{len(idok)}',
             mean_id=mean(r['uniform'] for r in v), mean_p8=mean(r['0.8'] for r in v), mean_p2=mean(r['0.2'] for r in v),
             mean_p8_given_id=mean(r['0.8'] for r in idok) if idok else float('nan'))
    summary.append(s)
    print(f"C{g[0]} T{g[1]} L{g[2]:>2} {m:>2} | {len(idok)}/{m} [{lo:.2f},{hi:.2f}] | {p8}/{m} | {both}/{m} | {s['p8_given_id']} "
          f"(mean p.8 {s['mean_p8_given_id']:.3f}) | {s['mean_id']:.3f} | {s['mean_p8']:.3f} | {s['mean_p2']:.3f}")
with open(out / 'summary.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(summary[0])); w.writeheader(); [w.writerow(s) for s in summary]
