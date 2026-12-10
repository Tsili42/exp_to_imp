import json,glob,statistics as st,collections,sys
def load(root):
    rows=[]
    for f in glob.glob(root+'/*/metrics.jsonl'):
        ev=[json.loads(l) for l in open(f)]
        cfg=ev[0]['config']
        pr=[e for e in ev if e['event']=='probe']; tr=[e for e in ev if e['event']=='train']
        fin=[e for e in ev if e['event']=='bias_sweep'][-1]['scores']['uniform']['strict_acc']
        c=next((p['stage'] for p in pr if p['id']['acc']<.9),None)
        rows.append(dict(n=cfg['n'],T=cfg['T'],L=cfg['loops'],drop=cfg['dropout'],ok=fin>.95,c=c,frac=(c/cfg['T'] if c else None),
            ce1000=next(e['mean_ce'] for e in tr if e['step']>=1000),
            endce=st.median([ [e['mean_ce'] for e in tr if e['stage']==s][-1] for s in range(1,(c or cfg['T']+1)) if [e for e in tr if e['stage']==s]] or [float('nan')])))
    return rows
for root in sys.argv[1:]:
    R=load(root); print(root, len(R))
    for L in (4,10,25):
        r=[x for x in R if x['L']==L]; f=[x for x in r if not x['ok']]
        cs=[x['c'] for x in f if x['c']]
        early=sum(1 for x in f if x['c'] and x['c']<=3)
        print(f" L{L}: ID ok {sum(x['ok'] for x in r)}/{len(r)}; failed {len(f)}: collapse stage median {st.median(cs) if cs else '-'} (stages<=3: {early}); "
              f"median CE@1000 {st.median(x['ce1000'] for x in r):.4f}; median pre-collapse end-of-stage CE {st.median(x['endce'] for x in r):.4f}")
