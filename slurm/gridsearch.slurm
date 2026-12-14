#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --array=1-5
#SBATCH --output=gridsearch-%A_%a.txt

set -eo pipefail
module purge
module load Julia/1.11.3-linux-x86_64

# one task for each alpha in [hyperparameter_grid], run in its own copy of the code
cd "${SLURM_SUBMIT_DIR:?}"
task_dir=$(mktemp -d)
trap 'rm -rf "$task_dir"' EXIT
cp -r *.jl config.toml scripts "$task_dir"
cd "$task_dir"
alpha=$(grep '^alpha = ' config.toml | tr -d '[],' | cut -d ' ' -f $((SLURM_ARRAY_TASK_ID + 2)))
sed -i "s/^alpha = .*/alpha = [$alpha]/" config.toml

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_hyperparameter_grid.jl -c gridsearch -n 6 -o output/hyperparameter_grid -N 1000
mkdir -p "$SLURM_SUBMIT_DIR/output"
cp -r output/hyperparameter_grid "$SLURM_SUBMIT_DIR/output"
