#!/bin/bash
#SBATCH --job-name=pds_ts_d25_d1
#SBATCH --output=pds_target_shift_d25_depth1_%j.out
#SBATCH --error=pds_target_shift_d25_depth1_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Target-shift curriculum, d=25, **1 hidden layer** (depth=1 in
# FeedforwardNN convention -> 2 linear layers: input->hidden->output).
# Otherwise same setup as submit_target_shift_d25.slurm.

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting Target-Shift d=25 depth=1 on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_target_shift_d25_depth1.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

python run_target_shift.py 25 \
    --domain bipolar \
    --epochs 150 \
    --depth 1 \
    --track-first-layer \
    --max-wall-seconds 28200 &
child_pid=$!
wait "$child_pid"

deactivate
echo "Job completed at $(date)."
