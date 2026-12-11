"""python3 analyze_nl.py NAME : per-variant success/means for a NextLat job's retrieved runs."""
import json, glob, statistics as st, sys, re, collections
rows = []
for f in glob.glob(f'/tmp/lor-loop5/seeds10/nl-{sys.argv[1]}/retrieved/*/metrics.jsonl'):
    ev = [json.loads(l) for l in open(f)]; c = ev[0]['config']
    sw = [e for e in ev if e['event'] == 'bias_sweep'][-1]['scores']
    v = re.search(r'-V(\w+)$', f.split('/')[-2]); v = v[1] if v else 'base'
    tr = [e for e in ev if e['event'] == 'train']
    rows.append(dict(v=v, n=c['n'], T=c['T'], seed=c['seed'], id=sw['uniform']['strict_acc'], p8=sw['0.8']['strict_acc'],
                     p2=sw['0.2']['strict_acc'], lh=st.mean(e.get('nextlat_h', 0) for e in tr[-5:]),
                     sps=st.median(e['steps_per_second'] for e in tr[2:])))
print('variant | cell | n | ID>95 | p8>95 | mean ID | mean p.8 | steps/s')
for v in sorted({r['v'] for r in rows}):
    for n, T in sorted({(r['n'], r['T']) for r in rows}):
        r = [x for x in rows if (x['v'], x['n'], x['T']) == (v, n, T)]
        if not r: continue
        print(f"{v:8s} | C{n} T{T} | {len(r)} | {sum(x['id']>.95 for x in r)} | {sum(x['p8']>.95 for x in r)} | "
              f"{st.mean(x['id'] for x in r):.3f} | {st.mean(x['p8'] for x in r):.3f} | {st.median(x['sps'] for x in r):.0f}")
    r = [x for x in rows if x['v'] == v]
    print(f"{v:8s} | ALL     | {len(r)} | {sum(x['id']>.95 for x in r)} | {sum(x['p8']>.95 for x in r)} | {st.mean(x['id'] for x in r):.3f} | {st.mean(x['p8'] for x in r):.3f}")
json.dump(rows, open(f'/tmp/lor-loop5/seeds10/nl-{sys.argv[1]}/rows.json', 'w'))
