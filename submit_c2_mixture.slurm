#!/bin/bash
#SBATCH --job-name=c2_mix
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --open-mode=append
#SBATCH --output=outfiles/c2_mix_%A_%a.out
#SBATCH --error=outfiles/c2_mix_%A_%a.err
#SBATCH --array=1-105%30
#SBATCH --exclude=g0,g7

# C2 curriculum-vs-mixture comparison sweep.
# Grid: 3 T values × 7 curr_types × 5 seeds = 105 configs (see launch_c2_mixture.py).
# Per-job footprint:
#   - GPU: GPT-2 (depth=4, d_embd=256) on seq_len up to 2*T+1=41 with B=128 — fits in any GPU on this cluster.
#   - CPU: 1 main + 1 training DataLoader worker + 4 OOD DataLoader workers (per-stage eval uses num_workers=0).
#   - Mem: ~1-2 GB; not scheduled on this cluster (CR_CPU).
#   - Disk: ~1-2 MB of npy/png per config -> ~200 MB total under ./results_exp_to_imp_post_summer/.
# %30 caps simultaneous tasks so we don't hog the queue.

PROJECT_DIR="/share/project/medvedev-projects/exp_to_imp"
PYTHON="/share/project/medvedev-projects/miniconda/envs/project_env/bin/python"

cd "${PROJECT_DIR}"

mkdir -p outfiles

echo "[$(date)] Starting array task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

"${PYTHON}" launch_c2_mixture.py "${SLURM_ARRAY_TASK_ID}"
exit_code=$?

echo "[$(date)] Array task ${SLURM_ARRAY_TASK_ID} exited with code ${exit_code}"
exit "${exit_code}"
