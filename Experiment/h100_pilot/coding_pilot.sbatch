#!/bin/bash
#SBATCH --job-name=token-coding-h100
#SBATCH --time=00:55:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="${SLURM_SUBMIT_DIR:?submit from the pilot directory}"
root="${PILOT_RUN_ROOT:-${SCRATCH:?}/token_experiment/runs/coding-pilot}"
bundles="${1:?pass the root of the registered source bundles}"
export VLLM_LOGGING_LEVEL=INFO PILOT_GPU=H100

for profile in devstral large gpt-oss; do
  issues=(pytest-dev__pytest-7521 pytest-dev__pytest-7571)
  if [[ "$profile" == large ]]; then issues=(pytest-dev__pytest-7571 pytest-dev__pytest-7521); fi
  PILOT_PROFILE="$profile" PILOT_RUN_ROOT="$root/$profile" \
    srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus-per-task=1 \
    bash "$here/sherlock.sbatch" file-attempts "$bundles" "${issues[@]}"
done
