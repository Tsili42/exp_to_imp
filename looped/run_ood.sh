#!/usr/bin/env bash
# One fresh six-GPU working directory; retrain matched controls rather than reuse different measurements.
# Optional $OOD_TRANSFER directory: export final inference-only states there (private scratch).
set -euo pipefail
export OMP_NUM_THREADS=1
root=${1:?output directory}; loops=${2:-4}; mkdir -p "$root"
case "$loops" in 4|10|25) ;; *) echo "expected 4, 10 or 25 passes" >&2; exit 2;; esac
run_one() {
  local n=$1 seed=$2 law=$3 gpu=$4 dir="$root/c$1-s$2-$3-L${loops}"
  mkdir -p "$dir"; local resume=(); [[ ! -f "$dir/last.pt" ]] || resume=(--resume)
  CUDA_VISIBLE_DEVICES=$gpu python -u -m looped.train --n "$n" --T 25 --arch tied --layers-per-loop 1 --loops "$loops" \
    --curriculum left --train-distribution "$law" --ood-diagnostics --seed "$seed" --out "$dir" "${resume[@]}" \
    | awk '/"event":"(setup|stage|bias_sweep|final)"/ {print; fflush()}'
  python - "$dir" "${OOD_TRANSFER:-}" <<'PY'
import base64,gzip,hashlib,json,os,sys
from pathlib import Path
p=Path(sys.argv[1]); raw=(p/'metrics.jsonl').read_bytes(); cfg=json.loads(raw.splitlines()[0]); run=cfg['run']
# Independent checksum + compressed copy of the entire curve, incl. diagnostics, in the cluster log.
encoded=base64.b64encode(gzip.compress(raw,mtime=0)).decode(); parts=[encoded[i:i+2200] for i in range(0,len(encoded),2200)]; sha=hashlib.sha256(raw).hexdigest()
for i,part in enumerate(parts): os.write(1,f'RUN_ARCHIVE {run} {sha} {i} {len(parts)} {part}\n'.encode())
if sys.argv[2]:
 import torch
 target=Path(sys.argv[2]); target.mkdir(parents=True,exist_ok=True)
 ck=torch.load(p/'last.pt',weights_only=True,map_location='cpu');assert ck['done']==50000
 f=target/(run+'.pt'); tmp=f.with_suffix('.tmp');torch.save(dict(config=ck['cfg'],step=ck['done'],commit=cfg['commit'],model=ck['model']),tmp);os.replace(tmp,f)
 checksum=hashlib.sha256(f.read_bytes()).hexdigest(); f.with_suffix('.sha256').write_text(checksum+'\n')
 print(f'WEIGHTS_READY {run} {f.stat().st_size} {checksum}',flush=True)
PY
}
# Optional two-GPU layout: one counter, both training laws for each seed in parallel.
# These runs are identical to the six-GPU layout; only placement/order changes.
if [[ -n ${OOD_PAIR_COUNTER:-} ]]; then
  case "$OOD_PAIR_COUNTER" in 3|5) ;; *) echo 'Expected counter 3 or 5' >&2; exit 2;; esac
  for seed in 42 43 44; do
    run_one "$OOD_PAIR_COUNTER" "$seed" uniform 0 & p0=$!
    run_one "$OOD_PAIR_COUNTER" "$seed" broad 1 & p1=$!
    status=0; wait "$p0" || status=1; wait "$p1" || status=1; [[ $status == 0 ]] || exit "$status"
  done
  echo "C${OOD_PAIR_COUNTER}_WAVE_COMPLETE"; exit 0
fi
for n in 3 5; do
  pids=(); gpu=0; status=0
  for seed in 42 43 44; do for law in uniform broad; do
    run_one "$n" "$seed" "$law" "$gpu" & pids+=("$!"); gpu=$((gpu+1))
  done; done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  [[ $status == 0 ]] || exit "$status"
  echo "C${n}_WAVE_COMPLETE"
done
