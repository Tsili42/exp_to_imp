#!/usr/bin/env bash
# bash looped/run_self_training.sh FRESH_ROOT pilot  OR  FRESH_ROOT {3|5|both} T [per_gpu]
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?fresh output root}; mode=${2:?pilot or counter}
mkdir -p "$root"
[[ ! -e "$root/main" && ! -e "$root/smoke" ]] || exit 2
common=(--arch untied --loops 4 --final-sweep-only)
if [[ $mode != pilot ]]; then
    T=${3:?horizon}; case "$mode:$T" in 3:15|3:25|5:15|5:25|both:15|both:25) ;; *) exit 2;; esac
    counters=("$mode"); if [[ $mode == both ]]; then counters=(3 5); fi
    # Surface live progress in addition to the queue heartbeat and final archives.
    (while sleep 45; do
        python - "$root/main" <<'PY'
import json,sys,pathlib
steps=[]
for p in pathlib.Path(sys.argv[1]).glob('*/metrics.jsonl'):
    lines=p.read_text().splitlines()
    rows=[json.loads(l) for l in lines if l.endswith('}')]
    steps.append(max([r.get('step',0) for r in rows]+[0]))
print('PROGRESS',sum(steps),sorted(steps),flush=True)
PY
    done) &
    beat=$!; trap 'kill "$beat" 2>/dev/null || true' EXIT
    python -u -m looped.run_queue "$root/main" --spread --counters "${counters[@]}" --lengths "$T" "${common[@]}" \
        --seeds 42-51 --per-gpu "${4:-3}" --extra --self-train --stage-eval 1024 --log-every 100 || {
            for f in "$root"/main/*/stdout.log; do if grep -q Traceback "$f"; then tail -15 "$f"; break; fi; done
            exit 1
        }
    echo "SELF_GRID_OK C$mode T=$T"
    exit 0
fi
(while sleep 40; do echo "PREFLIGHT_HEARTBEAT $(date -u +%T)"; done) &
beat=$!; trap 'kill "$beat" 2>/dev/null || true' EXIT
python -u - <<'PY'
import torch
print(torch.__version__,torch.cuda.get_device_name())
assert torch.cuda.is_bf16_supported()
PY
python -m unittest discover -s looped -p 'test_*.py'
args=(--arch untied --loops 4 --n 5 --T 25 --seed 88 --self-train --steps 50000
      --stage-eval 1024 --bias-sweep --out "$root/smoke" --log-every 100)
python -u -m looped.train "${args[@]}" --stop-after 2010 > "$root/before.log"
python -u -m looped.train "${args[@]}" --resume --stop-after 2200 > "$root/after.log"
python - "$root/smoke/metrics.jsonl" <<'PY'
import json,sys,math
rows=[json.loads(l) for l in open(sys.argv[1])]
assert [(r['done'],r['unique_blocks']) for r in rows if r['event']=='setup']==[(0,4),(2010,4)]
tr=[r for r in rows if r['event']=='train'];first=next(r for r in tr if r['step']==2000)
assert all(r['lr']==.0003 and math.isfinite(r['mean_ce']) and r['peak_gib']<22 for r in tr)
assert first['mean_ce']<tr[0]['mean_ce'] and tr[-1]['step']==2200
lab,=[r for r in rows if r['event']=='self_labels'];ev,=[r for r in rows if r['event']=='stage_eval']
assert lab['stage']==2 and lab['examples']==256000 and len(lab['correct_per_state'])==24
assert ev['stage']==1 and ev['examples_per_distribution']==1024
print('SELF_SMOKE_OK', 'CE',tr[0]['mean_ce'],first['mean_ce'],'lr',first['lr'],'resume',2010,
      'ups',first['steps_per_second'],'peak_gib',tr[-1]['peak_gib'],'generation_s',lab['generation_seconds'],
      'stage1_iid',ev['id']['paper_acc'],'suffix_exact',lab['exact_suffix']/256000,'overrides',lab['format_overrides'])
PY
python -u -m looped.run_queue "$root/pilot" --counters 3 --lengths 15 25 "${common[@]}" \
    --seeds 89-91 --per-gpu 3 --extra --self-train --steps 600 --log-every 20 --stage-eval 32 \
    --probe-examples 32 --eval-examples 64 > "$root/pilot.log" || {
        for f in "$root"/pilot/*/stdout.log; do if grep -q Traceback "$f"; then tail -15 "$f"; break; fi; done
        exit 1
    }
python - "$root/pilot.log" <<'PY'
import base64,collections,gzip,hashlib,json,sys,statistics,math
parts=collections.defaultdict(dict);timing=collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith('RUN_ARCHIVE '):
        _,name,sha,i,k,piece=line.split();parts[name,sha,int(k)][int(i)]=piece
assert len(parts)==6
for (name,sha,k),pieces in parts.items():
    raw=gzip.decompress(base64.b64decode(''.join(pieces[i] for i in range(k))))
    assert hashlib.sha256(raw).hexdigest()==sha
    rows=[json.loads(l) for l in raw.splitlines()];T=rows[0]['config']['T']
    assert rows[-1]['event']=='final' and rows[-2]['event']=='bias_sweep'
    assert len([r for r in rows if r['event']=='paired_offsets'])==T
    gen=[r for r in rows if r['event']=='self_labels'];tr=[r for r in rows if r['event']=='train']
    assert [r['stage'] for r in gen]==list(range(2,T+1)) and all(math.isfinite(r['mean_ce']) for r in tr)
    assert sum(r['examples'] for r in gen)==(600-600//T)*128
    assert tr[-1]['peak_gib']<22
    times=[r['steps_per_second'] for r in tr if r['step']%20==0 and r['step']>40]
    timing[T].append([statistics.median(times),sum(r['generation_seconds'] for r in gen),tr[-1]['peak_gib']])
print('SELF_PILOT_OK',json.dumps(timing))
PY
