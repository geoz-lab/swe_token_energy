#!/bin/bash
#SBATCH --job-name=token-model-pair
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="${SLURM_SUBMIT_DIR:?submit from the pilot directory}"
root="${PILOT_RUN_ROOT:-${SCRATCH:?}/token_experiment/runs/model-pair}"
export VLLM_LOGGING_LEVEL=INFO

# Keep the device fixed and let Slurm clean up each server at step exit.
for profile in gpt-oss devstral; do
  PILOT_PROFILE="$profile" PILOT_RUN_ROOT="$root/$profile" \
    srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --gpus-per-task=1 bash "$here/sherlock.sbatch" model-smoke
done
