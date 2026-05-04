#!/bin/bash
#SBATCH --job-name=rc_v2
#SBATCH --output=rc_v2_%j.out
#SBATCH --error=rc_v2_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Right curriculum d=25 target=12 v2 (compact layout, no separator).
# Required env vars:
#   DOMAIN          - bipolar | binary
#   HINT_MODE       - neutral | random
#   EPOCHS_PER_STAGE - integer (e.g. 50, 100)
#   CASE_INDEX      - 0 (direct) | 1 (curriculum)
#   RERUN_INDEX     - 0..2
#
# Layout: n_vars = d + num_hints = 25 + 11 = 36 (no separator).
# Curriculum: 12 stages (target sparsity = 12).
# Direct: trains for 2x the curriculum total epochs.
# Plotting: accuracy + loss panels; no projection / first-layer plots.

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

DOMAIN="${DOMAIN:?Must set DOMAIN}"
HINT_MODE="${HINT_MODE:?Must set HINT_MODE}"
EPOCHS_PER_STAGE="${EPOCHS_PER_STAGE:?Must set EPOCHS_PER_STAGE}"
CASE_INDEX="${CASE_INDEX:?Must set CASE_INDEX}"
RERUN_INDEX="${RERUN_INDEX:?Must set RERUN_INDEX}"

echo "Starting RC v2 d=25 t=12 DOMAIN=${DOMAIN} HINT=${HINT_MODE} EP=${EPOCHS_PER_STAGE} CASE=${CASE_INDEX} RERUN=${RERUN_INDEX} on $(hostname) at $(date)"
nvidia-smi
echo ""

trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid" 2>/dev/null' USR1

python run_right_curriculum.py 25 \
    --domain "${DOMAIN}" \
    --target-degree 12 \
    --num-stages 12 \
    --num-hints 11 \
    --removed-hint-mode "${HINT_MODE}" \
    --direct-multiplier 2.0 \
    --epochs "${EPOCHS_PER_STAGE}" \
    --compute-accuracy \
    --no-projections \
    --test-every 1000 \
    --case-index "${CASE_INDEX}" \
    --rerun-index "${RERUN_INDEX}" \
    --max-wall-seconds 28200 &
child_pid=$!

exit_code=0
while true; do
    wait "$child_pid"
    exit_code=$?
    if kill -0 "$child_pid" 2>/dev/null; then
        continue
    fi
    break
done
echo "[$(date)] Python child exited with code ${exit_code}"

deactivate

if [[ "${exit_code}" == "42" ]]; then
    echo "[$(date)] Checkpoint exit (code 42). Requeueing SLURM job ${SLURM_JOB_ID}."
    scontrol requeue "${SLURM_JOB_ID}"
    exit 0
elif [[ "${exit_code}" != "0" ]]; then
    echo "[$(date)] Python exited with code ${exit_code}. NOT requeueing."
    exit "${exit_code}"
fi

echo "Job completed at $(date)."
