#!/usr/bin/env bash
# Run from the repo root, one fresh 8-H100 batch job per T. No weights are reused.
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?output directory}; T=${2:?horizon 15 or 25}
case $T in 15|25) ;; *) exit 2;; esac
mkdir -p "$root"
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s looped -p 'test_*.py'
# A full-size, short end-to-end run on a single GPU for each direction. Resume
# mid-stage on the left and at the end of a stage on the right (no double copy).
for side in left right; do
    d="$root/smoke-$side"; stop=24; [[ "$side" != right ]] || stop=30
    args=(--arch untied --loops 4 --layers-per-loop 1 --curriculum "$side" --position-transfer retained
          --n 3 --T "$T" --seed 88 --steps $((15*T)) --out "$d" --bias-sweep --stage-eval 32
          --switch-eval 16 --probe-examples 32 --eval-examples 64 --log-every 5)
    CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --stop-after "$stop" > "$root/$side.first"
    CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --resume > "$root/$side.second"
    python - "$d/metrics.jsonl" "$T" "$side" "$stop" <<'PY'
import json, math, sys
file, horizon, side, stop = sys.argv[1:]; T = int(horizon)
a = [json.loads(line) for line in open(file)]
setup = [r for r in a if r['event']=='setup']
assert [(r['done'], r['unique_blocks']) for r in setup] == [(0,4),(int(stop),4)]
sw = [r for r in a if r['event']=='position_transfer']
assert [r['stage'] for r in sw] == list(range(2,T+1))
for r in sw:
    k = r['stage']; last = 2*T-k+1
    assert r['step'] == 15*(k-1) and r['last_dest'] == last
    assert r['first_dest'] == (T+1 if side=='left' else last)
    assert all(0 <= r[p]['length_and_final_acc'] <= r[p]['length_rate'] <= 1 for p in ('before','after'))
tr = [r for r in a if r['event']=='train']
assert all(math.isfinite(r['mean_ce']) and r['lr']==3e-4 for r in tr)
assert min(r['mean_ce'] for r in tr[1:]) < tr[0]['mean_ce'] and max(r['peak_gib'] for r in tr) < 35
assert len([r for r in a if r['event']=='stage_eval'])==T
assert a[-2]['event']=='bias_sweep' and set(a[-2]['scores'])=={'uniform','0.2','0.4','0.6','0.8'}
assert a[-1]['event']=='final' and a[-1]['step']==15*T
print('TRANSFER_SMOKE_OK', side, 'T', T, 'copies', len(sw), 'resume', stop, 'first_CE', tr[0]['mean_ce'],
      'last_CE', tr[-1]['mean_ce'], 'peak_GiB', max(r['peak_gib'] for r in tr), flush=True)
PY
done
# In the shared driver --arch untied --loops 4 means four distinct blocks, each
# applied ONCE. Control for left is the existing T-matched NextLat-off baseline.
variants='{"leftmove":["--curriculum","left","--position-transfer","retained","--switch-eval","128"],"rightmove":["--curriculum","right","--position-transfer","retained","--switch-eval","128"],"rightbase":["--curriculum","right"]}'
python -u -m looped.run_queue "$root/main" --counters 3 5 --lengths "$T" --loops 4 --arch untied \
    --seeds 42-51 --per-gpu 2 --variants "$variants" --final-sweep-only --extra --stage-eval 1024
echo "TRANSFER_GRID_OK T=$T"
