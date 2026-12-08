#!/usr/bin/env bash
# Gate the production grid on the new data path, every diagnostic family and checkpoint resume.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?fresh output directory}; loops=${2:-4}; mkdir -p "$root"
python -m unittest discover -s looped -p 'test_*.py' -v
args=(--n 5 --T 25 --arch tied --loops "$loops" --layers-per-loop 1 --curriculum left --seed 88
      --train-distribution broad --ood-diagnostics --steps 250 --eval-examples 128 --probe-examples 64 --log-every 25 --out "$root")
python -u -m looped.train "${args[@]}" --stop-after 23 > "$root/first.log"
python -u -m looped.train "${args[@]}" --resume > "$root/resumed.log"
python - "$root" "$loops" <<'PY'
import json,sys
from collections import Counter
from pathlib import Path
rows=[json.loads(s) for s in (Path(sys.argv[1])/'metrics.jsonl').read_text().splitlines()]
assert [r['done'] for r in rows if r['event']=='setup']==[0,23]
assert [r['step'] for r in rows if r['event']=='stage']==list(range(0,250,10))
assert all(r['unique_blocks']==1 and r['unrolled_depth']==int(sys.argv[2]) and r['config']['loops']==int(sys.argv[2]) for r in rows if r['event']=='setup')
d=[r for r in rows if r['event']=='ood_diagnostic']; assert len(d)==25*16
for stage in range(1,26):
 assert Counter(x['family'] for x in d if x['stage']==stage)==dict(region=7,fixed_sum=5,fixed_drift=4)
for x in d:
 m=x['measurement']; assert m['k']==x['stage']; assert m['acc']==(m['correct']/m['n_eval'] if m['n_eval'] else None)
 if x['family']=='region' and x['stage']==25 and m['region']=='suffix_only': assert m['pred_flips']==0
 if x['family']=='fixed_sum' and m['n_eval']: assert sum(m['n_by_residue'])==m['n_eval']
tr=[x for x in rows if x['event']=='train']; assert tr[-1]['mean_ce'] < tr[0]['mean_ce']
assert all(r['lr']==3e-4 and r['peak_gib']<72 for r in tr)
assert rows[-2]['event']=='bias_sweep' and set(rows[-2]['scores'])=={'uniform','0.2','0.4','0.6','0.8'}
assert rows[-1]['step']==250 and rows[-1]['event']=='final'
print('OOD_PREFLIGHT_OK', {'first_ce':tr[0]['mean_ce'],'last_ce':tr[-1]['mean_ce'],'peak_GiB':max(r['peak_gib'] for r in tr),'diagnostics':len(d)},flush=True)
PY
