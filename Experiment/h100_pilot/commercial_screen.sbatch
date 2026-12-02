#!/bin/bash
#SBATCH --job-name=token-commercial-screen
#SBATCH --time=03:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
umask 077

here="${SLURM_SUBMIT_DIR:?submit from the pilot directory}"
task_dir="${1:?pass the staged task directory}"
credentials="${2:?pass the absolute path to the managed credential config}"
provider="${3:?choose OpenAI, Anthropic, or Gemini}"
conda_base="${CONDA_BASE:-${GROUP_HOME:?}/${USER:?}/miniconda3}"
python="$conda_base/envs/token-energy-exp1/bin/python"
local_dir="${L_SCRATCH_JOB:?run via Sherlock Slurm}"
project="${SCRATCH:?}/token_experiment"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
[[ "$task_dir" = /* && "$credentials" = /* && -r "$credentials" ]]
(cd "$task_dir" && sha256sum --check SHA256SUMS)
issue="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["instance_id"])' \
  "$task_dir/visible-issue.json")"
sequence="$("$python" - "$here" "$issue" "$task_dir/task.sif.oci" "$provider" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from commercial_plan import assignments
issue, receipt, provider = sys.argv[2:]
selected = [row for row in assignments() if row["stage"] == "screen"
            and row["issue"] == issue and row["provider"] == provider]
[expected] = {row["task_image"] for row in selected}
if Path(receipt).read_text().strip() != expected:
    raise ValueError("Task image receipt disagrees with the registered digest")
for row in selected:
    print(row["model"], row["repeat"])
PY
)"

result="$project/commercial-runs/$SLURM_JOB_ID"
mkdir -p "$(dirname "$result")" "$project/commercial-study-slots/$issue"
mkdir "$result"
cd "$local_dir"
mkdir "$local_dir/apptainer-tmp"
export APPTAINER_TMPDIR="$local_dir/apptainer-tmp"

while read -r model repeat; do
    slot="$model-$repeat"
    apptainer build --sandbox "$local_dir/$slot" "$task_dir/task.sif"
    # A durable slot prevents repeated spending for the same registered execution.
    mkdir "$project/commercial-study-slots/$issue/$slot"
    printf '%s\n' "$SLURM_JOB_ID" > "$project/commercial-study-slots/$issue/$slot/job"
    "$python" "$here/commercial_agent.py" --model "$model" --repeat "$repeat" \
        --task "$task_dir/visible-issue.json" --sandbox "$local_dir/$slot" \
        --credentials-env "$credentials" --output "$result/$slot"
    printf 'Completed usage collection for %s %s\n' "$issue" "$slot"
done <<< "$sequence"
