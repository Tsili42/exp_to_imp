#!/usr/bin/env bash
# Run on the cluster before the six longer simulations. No production seed is reused.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:-$(mktemp -d)}; mkdir -p "$root"
python -m unittest discover -s looped -p 'test_*.py' -v
mode=${2:-inductive}
case "$mode" in
   inductive) curr=inductive; layers=1;;
   left2x4) curr=left; layers=2;;
   *) exit 2;;
esac
args=(--n 5 --T 25 --arch tied --loops 4 --curriculum "$curr" --layers-per-loop "$layers" --seed 88 --steps 250 --eval-examples 128 --probe-examples 128 --log-every 25 --out "$root")
python -u -m looped.train "${args[@]}" --stop-after 23
python -u -m looped.train "${args[@]}" --resume
python - "$root" "$layers" "$mode" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(s) for s in (Path(sys.argv[1])/'metrics.jsonl').read_text().splitlines()]
assert all(r['unique_blocks']==int(sys.argv[2]) and r['unrolled_depth']==4*int(sys.argv[2]) for r in rows if r['event']=='setup')
assert [r['done'] for r in rows if r['event']=='setup']==[0,23]
assert [r['step'] for r in rows if r['event']=='stage']==list(range(0,250,10))
assert [r['id']['prefix'] for r in rows if r['event']=='probe']==list(range(1,26))
t=[r for r in rows if r['event']=='train']; assert t[-1]['mean_ce']<t[0]['mean_ce']
assert all(r['lr']==0.0003 and r['peak_gib']<72 for r in t)
assert rows[-1]['event']=='final' and rows[-1]['step']==250
print(sys.argv[3].upper()+'_PREFLIGHT_OK',flush=True)
PY
