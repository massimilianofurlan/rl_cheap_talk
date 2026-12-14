#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=epsilon_greedy-%j.txt

set -e
module purge
module load Julia/1.11.3-linux-x86_64

# one job at a time for each alpha in {0.1, 0.01, 0.005, 0.001}: set alpha_s, alpha_r in [eps-greedy] of config.toml
srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c eps-greedy -n 6 -N 1000 --step_bias=0.005 -o output/epsilon_greedy
