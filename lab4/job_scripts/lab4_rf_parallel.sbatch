#!/bin/bash
#SBATCH --job-name=lab4_rf_par
#SBATCH --output=lab4_rf_par_%j.out
#SBATCH --error=lab4_rf_par_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G

module purge
module load python

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Adjust this to your own environment name

source ~/.bashrc
conda activate lab4

python ../scripts/run_lab4_cv_rf.py --mode parallel --workers 10 --data-dir ../data
