#!/bin/bash
#SBATCH --job-name=lab4_rf_seq
#SBATCH --output=lab4_rf_seq_%j.out
#SBATCH --error=lab4_rf_seq_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

module purge
module load python

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Adjust this to your own environment name
source ~/.bashrc
conda activate lab4

python ../scripts/run_lab4_cv_rf.py --mode sequential --data-dir ../data
