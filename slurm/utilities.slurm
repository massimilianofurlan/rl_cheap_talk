#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=utilities-%j.txt

set -e
module purge
module load Julia/1.11.3-linux-x86_64

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/fourthpower -n 6 -l fourth -N 1000 --step_bias=0.005
srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/power32 -n 6 -l power32 -N 1000 --step_bias=0.005


