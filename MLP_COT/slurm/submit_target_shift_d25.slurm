#!/bin/bash
#SBATCH --job-name=pds_ts_d25
#SBATCH --output=pds_target_shift_d25_%j.out
#SBATCH --error=pds_target_shift_d25_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Target-shift curriculum, d=25.
#  - input is uniform on {-1,+1}^25 (NO hint variables — n_vars=d, not 2d)
#  - 25 stages: at stage k the network trains against x1*..*xk
#  - 2-layer (depth=2) network, otherwise same hyperparams as the previous
#    d25 right-curriculum experiment
#  - tracks projections to x1, x4, x8, x16, x24, x1..x4, x1..x12, x1..x25
#    (= the basis from the d25/target=12 run + full parity)
#  - tracks first-layer weights at every test step

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting Target-Shift d=25 on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_target_shift_d25.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

python run_target_shift.py 25 \
    --domain bipolar \
    --epochs 150 \
    --track-first-layer \
    --max-wall-seconds 28200 &
child_pid=$!
wait "$child_pid"

deactivate
echo "Job completed at $(date)."
