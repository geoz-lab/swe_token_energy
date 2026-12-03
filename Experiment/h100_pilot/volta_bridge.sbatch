#!/bin/bash
#SBATCH --job-name=token-fp16-bridge
#SBATCH --time=02:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="${SLURM_SUBMIT_DIR:?submit from the protocol directory}"
gpu="${1:?Expected V100 or H100}"
[[ "$gpu" == V100 || "$gpu" == H100 ]]
qwen="$GROUP_HOME/$USER/miniconda3/envs/qwen/bin/python"
meter_python="$GROUP_HOME/$USER/miniconda3/envs/token-energy-exp2/bin/python"
assets="$SCRATCH/token_experiment/pilot-assets"
run="$SCRATCH/token_experiment/runs/$SLURM_JOB_ID-fp16"
if (( ${SLURM_RESTART_COUNT:-0} )); then run="$run-restart-$SLURM_RESTART_COUNT"; fi
mkdir "$run"
cd "${L_SCRATCH_JOB:?run within a Slurm allocation}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HOME="$assets/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$PWD/xdg"
snapshot="$HF_HOME/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242"
mkdir "$PWD/nvml"
nvml_source="$("$meter_python" -c 'import importlib.util; print(importlib.util.find_spec("pynvml").origin)')"
cp "$nvml_source" "$PWD/nvml/pynvml.py"
PYTHONPATH="$PWD/nvml" "$qwen" "$here/fp16_bridge.py" "$snapshot" "$run" --gpu "$gpu" > "$run/generation.log" 2>&1
