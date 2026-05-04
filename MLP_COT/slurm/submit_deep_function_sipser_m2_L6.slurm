#!/bin/bash
#SBATCH --job-name=pds_sipser_m2_L6
#SBATCH --output=pds_sipser_m2_L6_%j.out
#SBATCH --error=pds_sipser_m2_L6_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Sipser-style alternating AND/OR circuit, fan-in m=2, L=6, d=64.
# Random leaf polarity. Small student width to let depth barrier bite.
# 300 epochs per stage (6 stages = 1800 total).

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting Sipser m=2 L=6 d=64 on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_deep_function_sipser_m2_L6.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

python run_deep_function.py 64 \
    --fan-in 2 \
    --leaf-polarity \
    --mode both \
    --seed 42 \
    --epochs 300 \
    --depth 6 \
    --width 128 \
    --track-first-layer \
    --max-wall-seconds 28200 &
child_pid=$!
wait "$child_pid"

deactivate
echo "Job completed at $(date)."
