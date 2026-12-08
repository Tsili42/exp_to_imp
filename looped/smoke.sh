#!/usr/bin/env bash
# Run on one CUDA GPU from the repository root. Fresh scratch dir only.
set -euo pipefail
export OMP_NUM_THREADS=1
ROOT=${1:-$(mktemp -d)}
mkdir -p "$ROOT"
python -m unittest discover -s looped -p 'test_*.py' -v
# Exercise real tensor dimensions at T=15, including dropout and AdamW.
common=(--n 5 --T 15 --steps 200 --seed 42 --curriculum cot --log-every 25 --probe-examples 128 --eval-examples 128 --out "$ROOT/fullshape")
python -m looped.train "${common[@]}" --stop-after 100
python -m looped.train "${common[@]}" --resume
# Exercise the entire removal schedule including resume on a boundary.
small=(--n 5 --T 3 --width 64 --heads 8 --mlp 256 --steps 900 --curriculum left --seed 42 --log-every 100 --eval-examples 256 --probe-examples 128 --out "$ROOT/tiny")
python -m looped.train "${small[@]}" --stop-after 300
python -m looped.train "${small[@]}" --resume
python - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
r=Path(sys.argv[1]); rows=[json.loads(s) for s in (r/'fullshape/metrics.jsonl').read_text().splitlines()]
tr=[x for x in rows if x['event']=='train']; assert tr[-1]['mean_ce'] < tr[0]['mean_ce'] and tr[-1]['lr']==3e-4 and tr[-1]['peak_gib']<72
assert [x['done'] for x in rows if x['event']=='setup']==[0,100] and rows[-1]['event']=='final'
tiny=[json.loads(s) for s in (r/'tiny/metrics.jsonl').read_text().splitlines()]; assert [x['stage'] for x in tiny if x['event']=='stage']==[1,2,3] and tiny[-1]['event']=='final'
print('SMOKE_OK: unit tests, decreasing CE, memory, LR, resumed optimizers and stage transitions verified.',flush=True)
PY
