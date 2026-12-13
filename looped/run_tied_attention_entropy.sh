#!/usr/bin/env bash
# From repo root: bash looped/run_tied_attention_entropy.sh EMPTY_ROOT N T
# One 8-H100 batch job per counter and length; 30 new runs, no inference changes.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?fresh output root}; n=${2:?counter 3 or 5}; T=${3:?horizon 15 or 25}
case "$n:$T" in 3:15|3:25|5:15|5:25) ;; *) exit 2;; esac
mkdir -p "$root"
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s looped -p 'test_*.py'
# No training data from the smoke or pilot are reused. Gate on the maximum
# unrolled depth, full batch, all stages and a mid-stage checkpoint/resume.
args=(--arch tied --layers-per-loop 1 --loop-schedule fixed --curriculum left --train-distribution uniform
      --n "$n" --T "$T" --seed 88 --attention-entropy 0.01 --bias-sweep --loops 25 --steps $((20*T))
      --out "$root/smoke" --stage-eval 32 --eval-examples 64 --probe-examples 32 --log-every 10)
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --stop-after 25 > "$root/smoke.first"
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --resume > "$root/smoke.second"
python - "$root/smoke/metrics.jsonl" "$T" <<'PY'
import json, math, sys
path,T=sys.argv[1],int(sys.argv[2]); rows=[json.loads(line) for line in open(path)]
setup=[r for r in rows if r['event']=='setup']
assert [(r['done'],r['unique_blocks'],r['unrolled_depth']) for r in setup]==[(0,1,25),(25,1,25)]
assert all(r['config']['arch']=='tied' and r['config']['attention_entropy']==.01 for r in setup)
assert all(r['active_loops']==25 for r in rows)
tr=[r for r in rows if r['event']=='train']
for r in tr:
    h=r['mean_attention_entropy']
    assert len(r['layer_entropy'])==25 and math.isclose(h, sum(r['layer_entropy'])/25, abs_tol=3e-6)
    assert math.isclose(r['mean_ce']+.01*h,r['mean_total'],abs_tol=5e-6)
    assert math.isfinite(r['mean_total']) and r['lr']==3e-4 and r['peak_gib']<32
assert tr[-1]['mean_ce'] < tr[0]['mean_ce'] and tr[-1]['mean_total'] < tr[0]['mean_total']
assert [r['stage'] for r in rows if r['event']=='stage_eval']==list(range(1,T+1))
assert rows[-2]['event']=='bias_sweep' and set(rows[-2]['scores'])=={'uniform','0.2','0.4','0.6','0.8'}
assert rows[-1]['event']=='final' and rows[-1]['step']==20*T
print('TIED_ENTROPY_SMOKE_OK','resume=25', 'CE',tr[0]['mean_ce'],tr[-1]['mean_ce'],
      'peak_GiB',max(r['peak_gib'] for r in tr),'stage1_steps_per_sec',tr[2]['steps_per_second'],flush=True)
PY
common=(--counters "$n" --lengths "$T" --arch tied --loops 4 10 25 --final-sweep-only)
objective=(--attention-entropy 0.01 --curriculum left --loop-schedule fixed)
# Also check the three production argument combinations and the archive path.
python -u -m looped.run_queue "$root/pilot" "${common[@]}" --seeds 89 --gpus 3 --per-gpu 1 \
    --extra "${objective[@]}" --steps $((8*T)) --stage-eval 32 --eval-examples 64 --probe-examples 32 > "$root/pilot.log"
python - "$root/pilot.log" <<'PY'
import base64,gzip,hashlib,json,math,sys
parts={}
for line in open(sys.argv[1]):
    if line.startswith('RUN_ARCHIVE '):
        _,name,sha,i,count,encoded=line.split()
        parts.setdefault((name,sha,int(count)),{})[int(i)]=encoded
assert len(parts)==3
depths=[]
for (name,sha,count),group in parts.items():
    raw=gzip.decompress(base64.b64decode(''.join(group[i] for i in range(count)),validate=True))
    assert hashlib.sha256(raw).hexdigest()==sha
    rows=[json.loads(line) for line in raw.splitlines()]; cfg=rows[0]['config']; depth=cfg['loops'];depths.append(depth)
    assert rows[0]['unique_blocks']==1 and rows[0]['unrolled_depth']==depth and cfg['arch']=='tied'
    assert cfg['attention_entropy']==.01 and rows[-1]['event']=='final'
    assert all(r['active_loops']==depth for r in rows)
    for r in rows:
        if r['event']=='train':
            assert len(r['layer_entropy'])==depth
            assert math.isclose(r['mean_ce']+.01*sum(r['layer_entropy'])/depth,r['mean_total'],abs_tol=1e-5)
assert sorted(depths)==[4,10,25]
print('TIED_ENTROPY_PILOT_OK',sorted(depths),flush=True)
PY
python -u -m looped.run_queue "$root/main" "${common[@]}" --seeds 42-51 --per-gpu 2 \
    --extra "${objective[@]}" --stage-eval 1024
echo "TIED_ENTROPY_GRID_OK C$n T=$T"
