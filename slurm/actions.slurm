#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=3700
#SBATCH --time=48:00:00
#SBATCH --output=out/actions.txt

module purge
module load Julia/1.9.0-linux-x86_64

srun julia --threads 48 --check-bounds no scripts/run_experiment.jl -c basecase -o output/more_actions -n 6 -N 1000 -a 21 --step_bias=0.005
srun julia --threads 48 --check-bounds no scripts/run_experiment.jl -c basecase -o output/less_actions -n 6 -N 1000 -a 9 --step_bias=0.005

