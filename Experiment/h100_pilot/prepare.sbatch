#!/bin/bash
#SBATCH --job-name=token-h100-assets
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="${SLURM_SUBMIT_DIR:?submit from the pilot directory}"
source "$here/versions.env"
export PILOT_MODEL PILOT_MODEL_REVISION PILOT_VLLM_IMAGE
assets="${PILOT_ASSET_ROOT:-${SCRATCH:?}/token_experiment/pilot-assets}"
conda_base="${CONDA_BASE:-${GROUP_HOME:?}/${USER:?}/miniconda3}"
python="$conda_base/envs/token-energy-exp2/bin/python"
local_dir="${L_SCRATCH_JOB:?run via Sherlock Slurm}"
mkdir -p "$assets" "$local_dir/apptainer-tmp"
export HF_HOME="$assets/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=0
export APPTAINER_TMPDIR="$local_dir/apptainer-tmp" XDG_CACHE_HOME="$local_dir/cache"

image="$assets/vllm-v0.23.0.sif"
if [ ! -s "$image" ]; then
    apptainer pull --disable-cache "$local_dir/vllm.sif" "$PILOT_VLLM_IMAGE"
    # Explicit exec bypasses the image runscript. This check loads no GPU model.
    apptainer exec "$local_dir/vllm.sif" python3 -c 'import importlib.metadata as m; print(m.version("vllm"))'
    partial="$assets/.vllm-$SLURM_JOB_ID.sif"
    cp "$local_dir/vllm.sif" "$partial"
    mv "$partial" "$image"
fi

"$python" - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

revision = os.environ["PILOT_MODEL_REVISION"]
snapshot = Path(snapshot_download(
    repo_id=os.environ["PILOT_MODEL"], revision=revision, token=False, max_workers=4,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "merges.*", "vocab.*"],
))
index = json.loads((snapshot / "model.safetensors.index.json").read_text())
weights = {snapshot / name for name in index["weight_map"].values()}
if not weights or not all(path.is_file() and path.stat().st_size for path in weights):
    raise RuntimeError("The pinned model snapshot has missing weights")
print(f"Verified {len(weights)} weight shards at revision {revision}")
PY
printf '%s\n' "$PILOT_VLLM_IMAGE" > "$assets/.$PILOT_ASSET_RECEIPT-$SLURM_JOB_ID"
printf '%s\n' "$PILOT_MODEL_REVISION" >> "$assets/.$PILOT_ASSET_RECEIPT-$SLURM_JOB_ID"
mv "$assets/.$PILOT_ASSET_RECEIPT-$SLURM_JOB_ID" "$assets/$PILOT_ASSET_RECEIPT"
