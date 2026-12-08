#!/usr/bin/env bash
# Eight independent single-GPU processes on one 8-GPU node. No DDP, no local launch from submit host.
set -euo pipefail
export OMP_NUM_THREADS=1
wave=${1:?wave a or b}; root=${2:?output root}; mkdir -p "$root"
# n,length,architecture,curriculum,seed. Equal optimizer-update budgets across arms.
case "$wave" in
a) rows=('5 15 tied left 42' '5 15 untied left 42' '5 15 tied left 43' '5 15 untied left 43' '5 15 tied left 44' '5 15 untied left 44' '3 15 tied left 42' '5 15 tied none 42');;
b) rows=('5 25 tied left 42' '5 25 untied left 42' '5 25 tied left 43' '5 25 untied left 43' '5 25 tied left 44' '5 25 untied left 44' '3 15 tied left 43' '3 15 tied left 44');;
*) echo 'Expected a or b' >&2; exit 2;; esac
pids=(); status=0
for i in "${!rows[@]}"; do
    read -r n t arch curr seed <<< "${rows[i]}"
    out="$root/c${n}-t${t}-${arch}-${curr}-${seed}"
    resume=(); if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
    CUDA_VISIBLE_DEVICES=$i python -u -m looped.train --n "$n" --T "$t" --arch "$arch" --curriculum "$curr" --seed "$seed" --out "$out" "${resume[@]}" & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
