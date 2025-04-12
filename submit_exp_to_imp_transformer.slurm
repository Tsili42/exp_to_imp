#!/bin/bash
#SBATCH --job-name=exp_to_imp_transformer-smallT
#SBATCH --open-mode=append
#SBATCH --output=./outfiles/%x_%j.out
#SBATCH --error=./outfiles/%x_%j.err
#SBATCH --export=ALL
#SBATCH --time=1:50:00
#SBATCH --nodes=1
#SBATCH --mem=10G
#SBATCH --mail-type=END
#SBATCH --gres=gpu:1
#SBATCH --mail-user=nt2231@nyu.edu
#SBATCH -c 1

#SBATCH --array=0-71

singularity exec --nv --overlay $SCRATCH/overlay-50G-10M.ext3:ro /scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c "

source /ext3/env.sh

python3 -u ./exp_to_imp_transformer.py $SLURM_ARRAY_TASK_ID
"
