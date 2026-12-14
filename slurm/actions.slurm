#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=actions-%j.txt

set -e
module purge
module load Julia/1.11.3-linux-x86_64

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/more_actions -n 6 -N 1000 -a 21 --step_bias=0.005
srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -o output/less_actions -n 6 -N 1000 -a 9 --step_bias=0.005

