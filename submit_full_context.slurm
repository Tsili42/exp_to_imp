#!/bin/bash
#SBATCH --job-name=exp_to_imp_S3_200k_e2e
#SBATCH --open-mode=append
#SBATCH --output=./outfiles/%x_%j.out
#SBATCH --error=./outfiles/%x_%j.err
#SBATCH --account=torch_pr_236_cds
#SBATCH --export=ALL
#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=25G
#SBATCH --mail-type=END
#SBATCH --gres=gpu:1
#SBATCH --mail-user=nt2231@nyu.edu
#SBATCH --comment="gpu_mps=yes"

#SBATCH --array=0-29

module purge

singularity exec --nv --overlay $SCRATCH/overlay-50G-10M.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c '

source /ext3/env.sh

mkdir -p ./outfiles

total_jobs=90
num_gpus=30
jobs_per_gpu=$(((total_jobs + num_gpus - 1) / num_gpus))

first=$((SLURM_ARRAY_TASK_ID * jobs_per_gpu))
last=$((first + jobs_per_gpu - 1))

if [ "$last" -ge "$total_jobs" ]; then
	last=$((total_jobs - 1))
fi

for ((I=first; I<=last; I++)); do
	log_file="./outfiles/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${I}.out"
	echo "[$(date)] Starting sweep_step=${I}" > "$log_file"
	python3 -u ./exp_to_imp_transformer_full_context.py "$I" >> "$log_file" 2>&1 &
done

wait
'
