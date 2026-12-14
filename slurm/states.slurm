#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=3700
#SBATCH --time=48:00:00
#SBATCH --output=out/states.txt

module purge
module load Julia/1.9.0-linux-x86_64

srun julia --threads 48 --check-bounds no scripts/run_experiment.jl -c basecase -o output/3states -n 3 -N 1000 --step_bias=0.005
srun julia --threads 48 --check-bounds no scripts/run_experiment.jl -c basecase -o output/9states -n 9 -N 1000 --step_bias=0.005


