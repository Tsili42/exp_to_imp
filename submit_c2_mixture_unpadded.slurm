#!/bin/bash
#SBATCH --job-name=c2_unpad
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --open-mode=append
#SBATCH --output=outfiles/c2_unpad_%A_%a.out
#SBATCH --error=outfiles/c2_unpad_%A_%a.err
#SBATCH --array=1-105%30
#SBATCH --exclude=g0,g7

# C2 unpadded sweep (gpt2, absolute positional embeddings, padded_input=False).
# Grid: 3 T values x 7 curr_types x 5 seeds = 105 configs (see launch_c2_mixture_unpadded.py).

PROJECT_DIR="/share/project/medvedev-projects/exp_to_imp"
PYTHON="/share/project/medvedev-projects/miniconda/envs/project_env/bin/python"

cd "${PROJECT_DIR}"

mkdir -p outfiles

echo "[$(date)] Starting array task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

"${PYTHON}" launch_c2_mixture_unpadded.py "${SLURM_ARRAY_TASK_ID}"
exit_code=$?

echo "[$(date)] Array task ${SLURM_ARRAY_TASK_ID} exited with code ${exit_code}"
exit "${exit_code}"
