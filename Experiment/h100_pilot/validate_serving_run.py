#!/usr/bin/env python3
"""Reconcile one GPU's bridge and replay traces before reporting results."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from compare_devices import identity, read_stage, replay_contrasts
from summarize import check_call, check_window

CHECKPOINT = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"


def validate_traces(directory, job_id, gpu_family, model, revision):
    bridge_meta, bridge, bridge_result = read_stage(directory, "bridge")
    replay_meta, replay, _ = read_stage(directory, "replay")
    version = (directory / "vllm-version.txt").read_text().strip()
    for expected_phase, meta in (("bridge", bridge_meta), ("replay", replay_meta)):
        if (meta["phase"], str(meta["job_id"]), meta["gpu_family"]) != (expected_phase, job_id, gpu_family):
            raise ValueError("Unexpected phase, Slurm job or GPU family")
        if identity(meta) != (model, revision):
            raise ValueError("Unexpected model checkpoint")
    if (bridge_meta["gpu_uuid"], bridge_meta["driver"]) != (replay_meta["gpu_uuid"], replay_meta["driver"]):
        raise ValueError("Bridge and replay did not use the same GPU and driver")
    if version != "0.23.0":
        raise ValueError(f"Unexpected serving runtime version {version!r}")

    *calls, window = bridge
    if [row["index"] for row in calls] != list(range(32)) or window["kind"] != "bridge_window":
        raise ValueError("Bridge calls are incomplete or out of order")
    check_window(window)
    for row in calls:
        check_call(row)
    if sum(row["ttft_s"] for row in calls) > window["seconds"]:
        raise ValueError("Bridge call latencies exceed the serial measurement window")

    previous_end = window["end"]["monotonic_ns"]
    for index, row in enumerate(replay):
        if row["kind"] != "replay" or (row["block"], row["index"]) != divmod(index, 12):
            raise ValueError("Replay block or request order disagrees with the trace")
        previous_end = check_window(row, previous_end)
        check_call(row)
        if row["ttft_s"] > row["seconds"]:
            raise ValueError("Replay call latency exceeds its measurement window")
    contrasts = replay_contrasts(replay)
    warm_reuse = [(row["usage"]["prompt_tokens_details"]["cached_tokens"] / row["prompt"])
                  for row in replay if row["cache"] == "warm"]

    return {
        "job_id": job_id, "gpu": bridge_meta["gpu"], "driver": bridge_meta["driver"],
        "model": model, "revision": revision, "vllm_version": version,
        "measurement_boundary": "NVML GPU cumulative energy",
        "trace_sha256": {f"{phase}.jsonl": sha256((directory / f"{phase}.jsonl").read_bytes()).hexdigest()
                         for phase in ("bridge", "replay")},
        "bridge": {**bridge_result, "gpu_j": window["gpu_j"], "duration_s": window["seconds"]},
        "replay": {"windows": len(replay), "paired_blocks": 3, "minimum_warm_reuse_fraction": min(warm_reuse),
                   "median_warm_reuse_fraction": median(warm_reuse), **contrasts},
    }


def validate(directory, archive, job_id):
    summary = validate_traces(directory, job_id, "H100", CHECKPOINT, REVISION)
    with archive.open(newline="", encoding="utf-8") as stream:
        [reference] = [row for row in csv.DictReader(stream) if row["gpu_type"] == "H100"
                       and row["model"] == CHECKPOINT and row["max_concurrency"] == "1"
                       and row["input_len"] == "8192" and row["completed"] == "32"]
    reference_rate = float(reference["mean_power_w"]) / float(reference["total_token_throughput"])
    bridge = summary["bridge"]
    bridge.update(archived_gpu_j_per_nominal_token=reference_rate,
                  archived_median_ttft_s=float(reference["p50_ttft_ms"]) / 1000,
                  relative_difference_in_j_per_nominal_token=bridge["gpu_j_per_nominal_token"] / reference_rate - 1)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path, nargs="?", help="Archived local_serving_cells.csv for the H100 Qwen bridge")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--model", default=CHECKPOINT)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.archive:
        if (args.gpu, args.model, args.revision) != ("H100", CHECKPOINT, REVISION):
            parser.error("The archived comparison is for the registered H100 Qwen bridge")
        summary = validate(args.directory, args.archive, args.job_id)
    else:
        summary = validate_traces(args.directory, args.job_id, args.gpu, args.model, args.revision)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
