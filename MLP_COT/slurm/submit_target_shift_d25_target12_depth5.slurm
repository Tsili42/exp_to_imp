#!/bin/bash
#SBATCH --job-name=pds_ts_d25_t12
#SBATCH --output=pds_target_shift_d25_target12_depth5_%j.out
#SBATCH --error=pds_target_shift_d25_target12_depth5_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Target-shift curriculum, d=25, target = x1*..*x12, 11 stages.
# Stages: x1*x2, x1*x2*x3, ..., x1*..*x12.
# depth=5, width=1024, lr=3e-3, bs=64, 150 epochs, 3 reruns.

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting Target-Shift d=25 target=x1..x12 depth=5 on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_target_shift_d25_target12_depth5.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

python run_target_shift.py 25 \
    --domain bipolar \
    --target-degree 12 \
    --epochs 150 \
    --depth 5 \
    --track-first-layer \
    --max-wall-seconds 28200 &
child_pid=$!
wait "$child_pid"

deactivate
echo "Job completed at $(date)."
