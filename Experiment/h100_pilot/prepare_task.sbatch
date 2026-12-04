#!/bin/bash
#SBATCH --job-name=token-h100-task-assets
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="${SLURM_SUBMIT_DIR:?submit from the pilot directory}"
: "${1:?pass at least one registered issue ID}"
for instance in "$@"; do
    if [[ ! "$instance" =~ ^[a-zA-Z0-9_-]+$ ]]; then exit 2; fi
done
conda_base="${CONDA_BASE:-${GROUP_HOME:?}/${USER:?}/miniconda3}"
python="$conda_base/envs/token-energy-exp1/bin/python"
assets="${PILOT_ASSET_ROOT:-${SCRATCH:?}/token_experiment/pilot-assets}"
local_dir="${L_SCRATCH_JOB:?run via Sherlock Slurm}"
revision=c104f840cc67f8b6eec6f759ebc8b2693d585d4a
url="https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/$revision/data/test-00000-of-00001.parquet"

mkdir -p "$local_dir/apptainer-tmp"
export APPTAINER_TMPDIR="$local_dir/apptainer-tmp" XDG_CACHE_HOME="$local_dir/cache"
curl -fsSL --max-time 90 "$url" -o "$local_dir/dataset.parquet"
for instance in "$@"; do
    task_dir="$local_dir/$instance"
    mkdir "$task_dir"
    oci="$("$python" "$here/extract_task.py" "$instance" "$local_dir/dataset.parquet" "$task_dir/visible-issue.json")"
    apptainer pull --disable-cache "$task_dir/task.sif" "$oci"

    result="$assets/task-images/$instance/$SLURM_JOB_ID"
    mkdir -p "$result"
    cp "$task_dir/visible-issue.json" "$task_dir/task.sif" "$result/"
    (cd "$result" && sha256sum task.sif visible-issue.json > SHA256SUMS)
    printf '%s\n' "$oci" > "$result/task.sif.oci"
    printf 'Staged task image and visible metadata in %s\n' "$result"
done
