#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=discounting-%j.txt

set -eo pipefail
module purge
module load Julia/1.11.3-linux-x86_64

# run the experiment on branch discount-factor
cd "${SLURM_SUBMIT_DIR:?}"
branch=discount-factor
commit=$(git rev-parse --verify --quiet "refs/heads/$branch" || git rev-parse --verify "refs/remotes/origin/$branch")
branch_dir=$(mktemp -d)
trap 'rm -rf "$branch_dir"' EXIT
git archive "$commit" | tar -x -C "$branch_dir"
cd "$branch_dir"
grep -Fq "[BRANCH] $branch" file_io.jl || { echo "incorrect branch, expected $branch" >&2; exit 1; }

srun julia --threads "$SLURM_CPUS_PER_TASK" --check-bounds no scripts/run_experiment.jl -c basecase -n 6 -N 1000 --step_bias=0.005 -o "$SLURM_SUBMIT_DIR/output/discounting"
