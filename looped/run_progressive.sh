#!/usr/bin/env bash
# On a fresh 8-H100 compute job in the repo root. Exit releases the node; run_queue archives all metrics to stdout.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?path to fresh output root}
python -m unittest discover -s looped -p 'test_*.py'
# Full-width checkpoint/resume in the middle of stage 3 (two passes), then cross both later depth changes.
args=(--out "$root/smoke" --arch tied --loops 4 --loop-schedule progressive --n 3 --T 15 --seed 88
      --steps 300 --stage-eval 32 --eval-examples 64 --probe-examples 32 --log-every 10)
python -u -m looped.train "${args[@]}" --stop-after 45 > /tmp/progressive-smoke-1.log
python -u -m looped.train "${args[@]}" --resume > /tmp/progressive-smoke-2.log
python - "$root/smoke/metrics.jsonl" <<'PY'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]; setups = [r for r in rows if r['event']=='setup']
sched = [1]*2 + [2]*2 + [3]*4 + [4]*7
assert [(r['done'],r['active_loops'],r['unique_blocks']) for r in setups] == [(0,1,1),(45,2,1)]
assert all(r['stage_passes'] == sched for r in setups)
assert all(r['active_loops'] == sched[r['stage']-1] for r in rows if r.get('stage'))
assert [r['active_loops'] for r in rows if r['event']=='stage_eval'] == sched
tr = [r for r in rows if r['event']=='train']; assert all(math.isfinite(r['mean_ce']) and r['lr']==3e-4 for r in tr)
assert min(r['mean_ce'] for r in tr[1:]) < tr[0]['mean_ce'] and max(r['peak_gib'] for r in tr) < 35
assert rows[-1]['event']=='final' and rows[-1]['step']==300
print('PROGRESSIVE_SMOKE_OK', 'resumed_step=45', 'depths=',sched, 'peak_GiB=',max(r['peak_gib'] for r in tr), flush=True)
PY
python -u -m looped.run_queue "$root/main" --counters 3 5 --lengths 15 25 --loops 4 --seeds 42-51 \
    --per-gpu 2 --extra --loop-schedule progressive --stage-eval 1024
echo PROGRESSIVE_GRID_OK
