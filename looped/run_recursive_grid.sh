#!/usr/bin/env bash
# From repo root: bash looped/run_recursive_grid.sh CURRICULUM POSITIONS FRESH_ROOT pilot
# Per worker: bash looped/run_recursive_grid.sh CURRICULUM POSITIONS FRESH_ROOT N T [runs-per-GPU]
set -euo pipefail
export OMP_NUM_THREADS=1
curriculum=${1:?recursive curriculum}; positions=${2:?endpoint or local}; shift 2
case "$curriculum" in recursive-top-down|recursive-left) ;; *) exit 2;; esac
case "$positions" in local|endpoint) ;; *) exit 2;; esac
training=(--curriculum "$curriculum" --recursive-positions "$positions" --short-row-attention --attention-entropy 0)
root=${1:?fresh output root}; mode=${2:?pilot or counter}
mkdir -p "$root"
# Do not accidentally accept completed runs from another curriculum or position scheme.
label="$curriculum:$positions"
if [[ -e "$root/settings" ]]; then
    [[ $(cat "$root/settings") == "$label" ]] || { echo 'Output settings mismatch' >&2; exit 2; }
elif [[ -e "$root/main" || -e "$root/pilot" ]]; then
    echo 'Use a fresh output root per curriculum and position mode' >&2; exit 2
else
    echo "$label" > "$root/settings"
fi
printf 'RECURSIVE_SETTINGS %s %s\n' "$curriculum" "$positions"
common=(--arch tied --loops 4 10 25 --also-untied 4 --final-sweep-only)
if [[ "$mode" != pilot ]]; then
    T=${3:?horizon}; case "$mode:$T" in 3:15|3:25|5:15|5:25) ;; *) exit 2;; esac
    python -u -m looped.run_queue "$root/main" --counters "$mode" --lengths "$T" "${common[@]}" \
        --seeds 42-51 --per-gpu "${4:-2}" --extra "${training[@]}" --stage-eval 4096 --log-every 100
    echo "RECURSIVE_GRID_OK C$mode T=$T"
    exit 0
fi
# Pilot is separate from the 160 production runs. Gate 1: unit suite and a
# full-width training interruption/resume including an actual 4096-tree rollout.
(while sleep 40; do echo "PREFLIGHT_HEARTBEAT $(date -u +%T)"; done) &
beat=$!
trap 'kill "$beat" 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s looped -p 'test_*.py'
args=(--arch tied --loops 25 --n 3 --T 25 --seed 88 "${training[@]}" --steps 15000
      --stage-eval 4096 --bias-sweep --out "$root/smoke" --log-every 10)
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --stop-after 30 > "$root/before.log"
CUDA_VISIBLE_DEVICES=0 python -u -m looped.train "${args[@]}" --resume --stop-after 603 > "$root/after.log"
python - "$root/smoke/metrics.jsonl" "$curriculum" "$positions" <<'PY'
import json,sys,math
rows=[json.loads(l) for l in open(sys.argv[1])]
assert [(r['done'],r['unique_blocks'],r['unrolled_depth']) for r in rows if r['event']=='setup']==[(0,1,25),(30,1,25)]
assert rows[0]['config']['short_row_attention'] and rows[0]['config']['attention_entropy']==0
assert all([r['config']['curriculum'],r['config']['recursive_positions']]==sys.argv[2:] for r in rows if r['event']=='setup')
if sys.argv[2:] == ['recursive-top-down','endpoint']:
    assert [r['prompt_position_ids'][-1] for r in rows if r['event']=='stage']==[[11,24,25],[5,11,24,25]]
tr=[r for r in rows if r['event']=='train'];last=next(r for r in tr if r['step']==600)
assert all(r['lr']==.0003 and math.isfinite(r['mean_ce']) and r['peak_gib']<32 for r in tr)
assert last['mean_ce']<tr[0]['mean_ce']
ev,=[r for r in rows if r['event']=='stage_eval']
assert ev['examples_per_distribution']==4096 and ev['stage']==1
assert all('recursive_strict_acc' in ev[k] and 0<=ev[k]['paper_acc']<=1 for k in ('id','ood'))
# The terminal paused event records a step, not a stage number.
assert rows[-1]['event']=='paused' and rows[-1]['step']==tr[-1]['step']==603 and tr[-1]['stage']==2
print('RECURSIVE_SMOKE_OK','CE',tr[0]['mean_ce'],last['mean_ce'],'lr',last['lr'],'resume',30,
      'stage_1_updates_per_sec',last['steps_per_second'],'peak_gib',tr[-1]['peak_gib'],'examples_per_law',4096,flush=True)
PY
# Gate 2: two simultaneous learners/GPU. Exercise every contraction, all four
# architectures and both lengths; use small evaluation sets for this timing run.
python -u -m looped.run_queue "$root/pilot" --counters 5 --lengths 15 25 "${common[@]}" \
    --seeds 89-90 --per-gpu 2 --extra "${training[@]}" --steps 300 --log-every 4 \
    --stage-eval 128 --eval-examples 256 > "$root/pilot.log" || {
        grep -E '"ok": false|"event": "queue_done"' "$root/pilot.log" || true
        for f in "$root"/pilot/*/stdout.log; do if grep -q Traceback "$f"; then tail -20 "$f"; break; fi; done
        exit 1
    }
python - "$root/pilot.log" "$curriculum" "$positions" <<'PY'
import base64,collections,gzip,hashlib,json,math,statistics,sys
parts={};got=set(); timings=collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith('RUN_ARCHIVE '):
        _,name,sha,i,k,chunk=line.split()
        parts.setdefault((name,sha,int(k)),{})[int(i)]=chunk
for (name,sha,k),ch in parts.items():
    raw=gzip.decompress(base64.b64decode(''.join(ch[i] for i in range(k)),validate=True))
    assert hashlib.sha256(raw).hexdigest()==sha
    rows=[json.loads(l) for l in raw.splitlines()];cfg=rows[0]['config'];T=cfg['T']; L=cfg['loops']; arch=cfg['arch']
    code=('U' if arch=='untied' else 'L')+str(L)
    got.add((T,code,cfg['seed']))
    assert name==f'C5-T{T}-{code}-s{cfg["seed"]}'
    assert rows[0]['unrolled_depth']==L and rows[0]['unique_blocks']==(L if arch=='untied' else 1)
    assert cfg['short_row_attention'] and cfg['attention_entropy']==0 and cfg['train_distribution']=='uniform'
    assert [cfg['curriculum'],cfg['recursive_positions']]==sys.argv[2:]
    stages=[r for r in rows if r['event']=='stage']; ev=[r for r in rows if r['event']=='stage_eval']
    if cfg['curriculum']=='recursive-top-down':
        assert [r['root_operands'] for r in stages]==list(range(2,T+1))
        assert all(len(f['args'])==2 for r in stages for f in r['frames'][:-1])
        assert stages[-2]['frames'][0]==dict(start=T-2,stop=T,args=[T-2,T-1])
    if cfg['recursive_positions']=='endpoint':
        for r in stages:
            ends=list(range(T))+[f['stop']-1 for f in r['frames']]
            assert r['prompt_position_ids']==[[ends[i] for i in f['args']]+[T] for f in r['frames']]
        assert stages[-1]['prompt_position_ids']==[list(range(T+1))]
    assert [r['explicit_states'] for r in stages]==list(range(T-1,0,-1))
    assert stages[-1]['frames']==[dict(start=0,stop=T,args=list(range(T)))]
    assert [r['stage'] for r in ev]==list(range(1,T)) and ev[-1]['step']==300
    assert all(r[law]['strict_acc']==0 and r[law]['recursive_strict_acc']==r[law]['length_and_final_acc'] for r in ev[:-1] for law in ('id','ood'))
    assert rows[-1]['event']=='final' and rows[-1]['step']==300 and rows[-1]['stage']==T-1
    assert rows[-2]['event']=='bias_sweep' and set(rows[-2]['scores'])=={'uniform','0.2','0.4','0.6','0.8'}
    tr=[r for r in rows if r['event']=='train']
    assert all(r['lr']==3e-4 and math.isfinite(r['mean_ce']) and r['peak_gib']<32 and r['active_loops']==L for r in tr)
    # Avoid windows containing stage evaluations, startup or checkpointing.
    durations=[]
    for e in stages:
        sample=[1/r['steps_per_second'] for r in tr if r['stage']==e['stage'] and r['step']>=e['step']+8]
        durations += [statistics.median(sample)] * (2 if e==stages[-1] else 1)
    timings[T,code].append((statistics.mean(durations),tr[-1]['peak_gib']))
assert got=={(T,a,s) for T in (15,25) for a in ('L4','L10','L25','U4') for s in (89,90)}
for (T,code),items in sorted(timings.items()):
    print('RECURSIVE_TIMING',T,code,'sec/update',round(statistics.mean(v[0] for v in items),5),'peak_gib',round(max(v[1] for v in items),3))
print('RECURSIVE_PILOT_OK',len(got),'verified archives',flush=True)
PY
