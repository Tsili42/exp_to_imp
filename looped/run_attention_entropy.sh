#!/usr/bin/env bash
# From the repo root, on one 8-H100 batch worker per length. No models/checkpoints reused.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?output root}; T=${2:?length 15 or 25}
case $T in 15|25) ;; *) exit 2;; esac
mkdir -p "$root"
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s looped -p 'test_*.py'

# Exercise the full width, including the longest input at stage 1, then resume
# in the middle of stage 2 and finish a short version of all T stages.
d="$root/smoke"
args=(--arch untied --loops 4 --layers-per-loop 1 --curriculum left --train-distribution uniform
      --n 5 --T "$T" --seed 88 --steps $((40*T)) --out "$d" --attention-entropy 0.1
      --bias-sweep --stage-eval 32 --probe-examples 32 --eval-examples 64 --log-every 20)
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --stop-after 55 > "$root/smoke.first"
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --resume > "$root/smoke.second"
python - "$d/metrics.jsonl" "$T" <<'PY'
import json, math, sys
file, T = sys.argv[1], int(sys.argv[2]); rows = [json.loads(l) for l in open(file)]
setup = [r for r in rows if r['event']=='setup']
assert [(r['done'],r['unique_blocks'],r['unrolled_depth']) for r in setup] == [(0,4,4),(55,4,4)]
assert all(r['config']['attention_entropy']==.1 and r['config']['arch']=='untied' for r in setup)
tr = [r for r in rows if r['event']=='train']
for r in tr:
    h = r['mean_attention_entropy']
    assert 0 <= h <= math.log(2*T+1) and r['lr']==3e-4
    assert len(r['layer_entropy'])==4 and math.isclose(sum(r['layer_entropy'])/4, h, abs_tol=2e-6)
    assert math.isclose(r['mean_ce']+.1*h, r['mean_total'], abs_tol=5e-6)
    assert 0 <= r['mean_self_mass'] <= 1 and 0 <= r['q0_self_mass'] <= 1
    assert math.isfinite(r['mean_total']) and r['peak_gib'] < 34
assert tr[-1]['mean_ce'] < tr[0]['mean_ce'] and tr[-1]['mean_total'] < tr[0]['mean_total']
assert [r['stage'] for r in rows if r['event']=='stage_eval']==list(range(1,T+1))
assert rows[-2]['event']=='bias_sweep' and set(rows[-2]['scores'])=={'uniform','0.2','0.4','0.6','0.8'}
assert rows[-1]['event']=='final' and rows[-1]['step']==40*T
print('ENTROPY_SMOKE_OK', 'T',T,'resume',55,'CE',tr[0]['mean_ce'],tr[-1]['mean_ce'],
      'entropy',tr[0]['mean_attention_entropy'],tr[-1]['mean_attention_entropy'],
      'peak_GiB',tr[-1]['peak_gib'],'stage1_steps_per_sec',tr[2]['steps_per_second'],flush=True)
PY

# End-to-end check of the actual three variants and compressed log path before the full queue.
variants='{"e001":["--attention-entropy","0.001"],"e01":["--attention-entropy","0.01"],"e1":["--attention-entropy","0.1"]}'
common=(--lengths "$T" --loops 4 --arch untied --variants "$variants" --final-sweep-only)
python -u -m looped.run_queue "$root/pilot" --counters 3 --seeds 89 "${common[@]}" --gpus 3 --per-gpu 1 \
    --extra --steps $((10*T)) --stage-eval 32 --eval-examples 64 --probe-examples 32 --log-every 10 > "$root/pilot.log"
python - "$root" <<'PY'
import base64,gzip,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); parts={}
for line in (root/'pilot.log').read_text().splitlines():
    if line.startswith('RUN_ARCHIVE '):
        _,name,sha,i,count,encoded = line.split()
        parts.setdefault((name,sha,int(count)),{})[int(i)] = encoded
assert len(parts)==3
coeffs=[]
for (name,sha,count),group in parts.items():
    raw=gzip.decompress(base64.b64decode(''.join(group[i] for i in range(count)),validate=True))
    assert hashlib.sha256(raw).hexdigest()==sha
    rows=[json.loads(line) for line in raw.splitlines()]; coeffs.append(rows[0]['config']['attention_entropy'])
    assert rows[0]['unique_blocks']==4 and rows[-1]['event']=='final'
assert sorted(coeffs)==[.001,.01,.1]
print('ENTROPY_PILOT_OK', sorted(coeffs), flush=True)
PY
python -u -m looped.run_queue "$root/main" --counters 3 5 --seeds 42-51 "${common[@]}" --per-gpu 2 \
    --extra --stage-eval 1024
echo "ENTROPY_GRID_OK T=$T"
