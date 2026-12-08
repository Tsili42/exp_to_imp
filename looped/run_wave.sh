#!/usr/bin/env bash
# Independent looped runs, one GPU each. Use the published baselines; no untied jobs.
set -euo pipefail
export OMP_NUM_THREADS=1
wave=${1:?wave a, b, inductive, or left2x4}; root=${2:?output root}; mkdir -p "$root"
# n,length,architecture,curriculum,seed. Equal optimizer-update budgets across arms.
layers=1
case "$wave" in
a) rows=('5 15 tied left 42' '5 15 tied left 43' '5 15 tied left 44' '3 15 tied left 42' '5 15 tied none 42');;
b) rows=('5 25 tied left 42' '5 25 tied left 43' '5 25 tied left 44' '3 15 tied left 43' '3 15 tied left 44');;
inductive) rows=('3 25 tied inductive 42' '3 25 tied inductive 43' '3 25 tied inductive 44' '5 25 tied inductive 42' '5 25 tied inductive 43' '5 25 tied inductive 44');;
left2x4) layers=2; rows=('3 25 tied left 42' '3 25 tied left 43' '3 25 tied left 44' '5 25 tied left 42' '5 25 tied left 43' '5 25 tied left 44');;
*) echo 'Expected a, b, inductive, or left2x4' >&2; exit 2;; esac
pids=(); status=0
for i in "${!rows[@]}"; do
    read -r n t arch curr seed <<< "${rows[i]}"
    out="$root/c${n}-t${t}-${arch}-${curr}-${seed}"
    if [[ $layers != 1 ]]; then out="${out}-${layers}x4"; fi
    resume=(); if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
    CUDA_VISIBLE_DEVICES=$i python -u -m looped.train --n "$n" --T "$t" --arch "$arch" --layers-per-loop "$layers" --loops 4 --curriculum "$curr" --seed "$seed" --out "$out" "${resume[@]}" & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
