#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=basecase-%j.txt

set -e
module purge
module load Julia/1.11.3-linux-x86_64

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -n 6 -N 1000 --step_bias=0.005 -o output/basecase
srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -n 6 -N 1000 --step_bias=0.005 -o output/basecase_det --deterministic

