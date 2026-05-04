#!/bin/bash
#SBATCH --job-name=pds_df_d16_d2
#SBATCH --output=pds_deep_function_d16_depth2_%j.out
#SBATCH --error=pds_deep_function_d16_depth2_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Deep function (alternating circuit) d=16, L=4, network depth=2.
# Both target-shift and hinted curriculum. First-layer tracking.

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting Deep Function d=16 depth=2 on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_deep_function_d16_depth2.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

python run_deep_function.py 16 \
    --mode both \
    --seed 42 \
    --depth 2 \
    --epochs 300 \
    --max-wall-seconds 28200 &
child_pid=$!
wait "$child_pid"

deactivate
echo "Job completed at $(date)."
