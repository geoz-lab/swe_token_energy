#!/bin/bash
#SBATCH --job-name=token-h100-pilot
#SBATCH --time=00:35:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

here="$(cd "${SLURM_SUBMIT_DIR:?submit from the pilot directory}" && pwd)"
phase="${1:?usage: sbatch ... sherlock.sbatch telemetry|bridge|replay|model-smoke|compare|attempt|file-attempts|calibration|trace-replay}"
conda_base="${CONDA_BASE:-${GROUP_HOME:?}/${USER:?}/miniconda3}"
python="$conda_base/envs/token-energy-exp2/bin/python"
run_dir="${PILOT_RUN_ROOT:-${SCRATCH:?}/token_experiment/runs}/$SLURM_JOB_ID"
if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then run_dir="$run_dir-restart-$SLURM_RESTART_COUNT"; fi
gpu="${PILOT_GPU:-H100}"
mkdir -p "$(dirname "$run_dir")"
if [[ -d "$run_dir" ]]; then
    # A manual requeue can reuse the job ID without a restart suffix.
    run_dir="$(mktemp -d "$run_dir-attempt-XXXXXX")"
else
    mkdir "$run_dir"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
assets="${PILOT_ASSET_ROOT:-$SCRATCH/token_experiment/pilot-assets}"
export HF_HOME="${HF_HOME:-$assets/hf}" HF_HUB_OFFLINE=1
cd "${L_SCRATCH_JOB:?run via Sherlock Slurm}"
echo "phase=$phase job=$SLURM_JOB_ID outputs=$run_dir host=$(hostname)"
"$python" --version

case "$phase" in
  telemetry)
    "$python" "$here/pilot.py" telemetry "$run_dir/measurements.jsonl" --gpu "$gpu" --blocks 5 --seconds 60
    "$python" "$here/summarize.py" "$run_dir/measurements.jsonl" "$run_dir/summary.json"
    ;;
  bridge|replay|model-smoke|compare|attempt|file-attempts|calibration|trace-replay)
    source "$here/versions.env"
    export VLLM_SIF="$assets/vllm-v0.23.0.sif"
    expected="$(printf '%s\n' "$PILOT_VLLM_IMAGE" "$PILOT_MODEL_REVISION")"
    [[ -s "$VLLM_SIF" && "$(cat "$assets/$PILOT_ASSET_RECEIPT")" == "$expected" ]]
    : "${PILOT_VLLM_WRAPPER:?set to the existing exp2_token_gen/vllm_apptainer.sh}"
    port="${PILOT_PORT:-$(( 17000 + SLURM_JOB_ID % 10000 ))}"
    serve_args=(serve "$PILOT_MODEL" --revision "$PILOT_MODEL_REVISION"
      --host 127.0.0.1 --port "$port" --dtype bfloat16 --tensor-parallel-size 1
      --max-model-len 16384 --max-num-seqs 1 --enable-prefix-caching
      --enable-prompt-tokens-details)
    if [[ "$PILOT_MODEL_FORMAT" == mistral ]]; then
      serve_args+=(--tokenizer-mode mistral --config-format mistral --load-format mistral)
    fi
    if [[ "$phase" == attempt ]]; then
      [[ "$gpu" == H100 && "${PILOT_PROFILE:-large}" == large ]]
      serve_args+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder)
    fi
    server_version="$(bash "$PILOT_VLLM_WRAPPER" --version)"
    printf '%s\n' "$server_version" > "$run_dir/vllm-version.txt"
    printf '%s\n' "$VLLM_SIF" > "$run_dir/vllm-image.txt"
    export PILOT_MODEL_REVISION
    bash "$PILOT_VLLM_WRAPPER" "${serve_args[@]}" > "$run_dir/vllm.log" 2>&1 &
    server_pid=$!
    # The job allocation owns the server. Slurm tears down its remaining processes on exit.
    for i in $(seq 1 240); do
      if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
      kill -0 "$server_pid" || { tail -n 35 "$run_dir/vllm.log" >&2; exit 1; }
      sleep 5
    done
    curl -fsS "http://127.0.0.1:$port/health" >/dev/null
    if [[ "$phase" == trace-replay ]]; then
      [[ "$gpu" == H100 && "${PILOT_PROFILE:-large}" == large ]]
      manifest="${2:?pass the absolute trace-shape manifest path}"
      cp "$manifest" "$run_dir/trace-manifest.json"
      "$python" "$here/trace_replay.py" run "$run_dir/trace-manifest.json" \
        "$run_dir/trace-replay.jsonl" --port "$port" --model "$PILOT_MODEL"
    elif [[ "$phase" == calibration ]]; then
      [[ "$gpu" == H100 && "${PILOT_PROFILE:-large}" == large ]]
      token_file="${2:?pass the private calibration session token file}"
      meter_port="${3:?pass the calibration meter port}"
      "$python" "$here/calibration_meter.py" "$run_dir" "$token_file" "$PILOT_MODEL" \
        "$PILOT_MODEL_REVISION" "$meter_port" "$port" 6900
    elif [[ "$phase" == attempt ]]; then
      attempt_id="${2:?pass the registered issue:seed}"
      visible_issue="${3:?pass the absolute visible-issue JSON path}"
      task_image="${4:?pass the absolute reviewed and pinned SWE-bench SIF path}"
      [[ "$visible_issue" = /* && -s "$visible_issue" && "$task_image" = /* && -s "$task_image" ]]
      "$python" - "$here/tasks.csv" "$attempt_id" "$task_image.oci" <<'PYTHON'
import csv
from pathlib import Path
import sys

manifest, attempt_id, receipt = sys.argv[1:]
issue = attempt_id.rsplit(":", 1)[0]
with open(manifest, newline="") as stream:
    [expected] = [row["task_image"] for row in csv.DictReader(stream) if row["instance_id"] == issue]
if Path(receipt).read_text().strip() != expected:
    raise ValueError("Task image receipt does not match the registered OCI digest")
PYTHON
      export APPTAINER_TMPDIR="$PWD/apptainer-tmp"
      mkdir "$APPTAINER_TMPDIR"
      apptainer build --sandbox "$PWD/task-sandbox" "$task_image"
      sha256sum "$task_image" "$visible_issue" > "$run_dir/task-assets.sha256"
      "$python" "$here/measure_attempt.py" "$attempt_id" "$run_dir/attempt" --upstream-port "$port" \
        --adapter "$conda_base/envs/token-energy-exp1/bin/python" "$here/mini_adapter.py" \
        --task "$visible_issue" --sandbox "$PWD/task-sandbox"
    elif [[ "$phase" == file-attempts ]]; then
      [[ "$gpu" == H100 ]]
      bundles="${2:?pass the root of the registered source bundles}"
      budget="${PILOT_FILE_CALL_BUDGET:-40}"
      shift 2
      PILOT_OPENAI_BASE_URL="http://127.0.0.1:$port/v1" PILOT_MODEL="$PILOT_MODEL" \
        "$python" "$here/file_task.py" --preflight > "$run_dir/tool-preflight.jsonl"
      for issue in "$@"; do
        "$python" "$here/measure_attempt.py" "$issue:101" "$run_dir/$issue" \
          --upstream-port "$port" --model "$PILOT_MODEL" --call-budget "$budget" --max-tokens 1536 --wall-limit 360 \
          --adapter "$python" "$here/file_task.py" "$bundles/$issue"
      done
    elif [[ "$phase" == compare ]]; then
      for seed in 101 202 303; do
        "$python" "$here/pilot.py" bridge "$run_dir/bridge-$seed.jsonl" \
          --port "$port" --gpu "$gpu" --model "$PILOT_MODEL" --seed "$seed"
        "$python" "$here/summarize.py" "$run_dir/bridge-$seed.jsonl" "$run_dir/bridge-$seed-summary.json"
      done
      "$python" "$here/pilot.py" replay "$run_dir/replay.jsonl" \
        --port "$port" --gpu "$gpu" --model "$PILOT_MODEL"
      "$python" "$here/summarize.py" "$run_dir/replay.jsonl" "$run_dir/replay-summary.json"
    else
      phases=("$phase")
      if [[ "$phase" == model-smoke ]]; then phases=(bridge replay); fi
      for stage in "${phases[@]}"; do
        "$python" "$here/pilot.py" "$stage" "$run_dir/$stage.jsonl" --port "$port" --gpu "$gpu" --model "$PILOT_MODEL"
        "$python" "$here/summarize.py" "$run_dir/$stage.jsonl" "$run_dir/$stage-summary.json"
      done
    fi
    ;;
  *)
    echo "Unknown phase: $phase" >&2
    exit 2
    ;;
esac
