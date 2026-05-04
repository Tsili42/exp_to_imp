#!/bin/bash
#SBATCH --job-name=pds_ts_L4_sign
#SBATCH --output=pds_ts_L4_sign_%j.out
#SBATCH --error=pds_ts_L4_sign_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --time=8:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append

# Teacher-student: teacher depth=4, output=sign, d=20, teacher width=8.
# Student: depth=4, width=64 (small, to let depth barrier bite).
# 3 teacher seeds run sequentially; 300 epochs per stage.

PROJECT_DIR="/share/project/medvedev-projects/PDS"
cd "${PROJECT_DIR}"

source venv/bin/activate

echo "Starting teacher-student L=4 out=sign on $(hostname) at $(date)"
nvidia-smi
echo ""

export SLURM_SUBMIT_SCRIPT="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}/submit_teacher_student_L4_sign.slurm"
trap 'echo "Forwarding USR1 to $child_pid"; kill -USR1 "$child_pid"; wait "$child_pid"' USR1

for seed in 42 43 44; do
    echo ""
    echo "=== Seed $seed ==="
    python run_teacher_student.py \
        --d 20 \
        --teacher-depth 4 \
        --teacher-width 8 \
        --teacher-seed $seed \
        --output sign \
        --student-depth 4 \
        --student-width 64 \
        --epochs 300 \
        --max-wall-seconds 28200 &
    child_pid=$!
    wait "$child_pid"
done

deactivate
echo "Job completed at $(date)."
