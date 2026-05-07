#!/bin/bash
#SBATCH --job-name=c2_bu_hint_mix
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --output=outfiles/c2_bu_hint_mix_%A_%a.out
#SBATCH --error=outfiles/c2_bu_hint_mix_%A_%a.err
#SBATCH --array=1-45%15
#SBATCH --exclude=g0,g7

# C2 hard-removal MIXTURE-only sweep WITH length hints, 2x iters
# (gpt2, padded_input=False, hint_length=True, iters=100000).
# Grid: 3 T x 3 mix curr_types x 5 seeds = 45 (see launch_c2_batch_uniform_hint_mix.py).

PROJECT_DIR="/share/project/medvedev-projects/exp_to_imp"
PYTHON="/share/project/medvedev-projects/miniconda/envs/project_env/bin/python"

cd "${PROJECT_DIR}"

mkdir -p outfiles

echo "[$(date)] Starting array task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

"${PYTHON}" launch_c2_batch_uniform_hint_mix.py "${SLURM_ARRAY_TASK_ID}"
exit_code=$?

echo "[$(date)] Array task ${SLURM_ARRAY_TASK_ID} exited with code ${exit_code}"
exit "${exit_code}"
