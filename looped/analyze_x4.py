import json,glob,statistics as st
from math import comb
def fisher(a,n1,b,n2):
    K=a+b;N=n1+n2;p=lambda x: comb(n1,x)*comb(n2,K-x)/comb(N,K);p0=p(a)
    return sum(p(x) for x in range(max(0,K-n2),min(K,n1)+1) if p(x)<=p0*(1+1e-9))
def load(pat):
    out=[]
    for f in glob.glob(pat):
        ev=[json.loads(l) for l in open(f)]; c=ev[0]['config']
        if c['T']!=25: continue
        sw=[e for e in ev if e['event']=='bias_sweep'][-1]['scores']
        se=[e for e in ev if e['event']=='stage_eval']
        col=next((e['stage'] for e in se if e['id']['paper_acc']<.9),None)
        out.append(dict(n=c['n'],seed=c['seed'],steps=c['steps'],**{k:sw[k]['strict_acc'] for k in sw},col=col))
    return out
B='/tmp/lor-loop5/seeds10/'
sets={'untied 4-layer, 50k':load(B+'nl-final-t25/retrieved/*-Vbase/metrics.jsonl'),
      'untied 4-layer, 200k':load(B+'nl-x4-t25/retrieved/*/metrics.jsonl'),
      'looped 1x4, 50k':load(B+'se/retrieved/C*-T25-L4-*/metrics.jsonl'),
      'looped 1x4, 200k':load(B+'nl-x4loop-t25/retrieved/*/metrics.jsonl')}
ok=lambda r:r['uniform']>.95; p8=lambda r:r['0.8']>.95; both=lambda r:p8(r) and r['0.2']>.95
for k,R in sets.items():
    s=' | '.join(f"C{n}: {sum(ok(r) for r in R if r['n']==n)}/{sum(1 for r in R if r['n']==n)} ID, {sum(p8(r) for r in R if r['n']==n)} p8, {sum(both(r) for r in R if r['n']==n)} both, mean {st.mean(r['uniform'] for r in R if r['n']==n):.2f}/{st.mean(r['0.8'] for r in R if r['n']==n):.2f}" for n in (3,5))
    cols=[r['col'] for r in R if r['col']]
    print(f"{k:22s} {s} | pooled ID {sum(map(ok,R))}/{len(R)} p8 {sum(map(p8,R))} | collapses {len(cols)} median stage {st.median(cols) if cols else '-'}")
for a,b in (('untied 4-layer, 50k','untied 4-layer, 200k'),('looped 1x4, 50k','looped 1x4, 200k')):
    A,Bq=sets[a],sets[b]
    print(b,'vs',a,'ID p=%.3f'%fisher(sum(map(ok,A)),len(A),sum(map(ok,Bq)),len(Bq)),'p8 p=%.3f'%fisher(sum(map(p8,A)),len(A),sum(map(p8,Bq)),len(Bq)),
          'p8|ID', f"{sum(p8(r) for r in A if ok(r))}/{sum(map(ok,A))} -> {sum(p8(r) for r in Bq if ok(r))}/{sum(map(ok,Bq))}")
