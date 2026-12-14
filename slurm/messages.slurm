#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=messages-%j.txt

set -e
module purge
module load Julia/1.11.3-linux-x86_64

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/more_messages -n 6 -N 1000 -m 9 --step_bias=0.005
srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/less_messages -n 6 -N 1000 -m 3 --step_bias=0.005
