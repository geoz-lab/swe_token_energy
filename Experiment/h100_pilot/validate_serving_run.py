#!/usr/bin/env python3
"""Reconcile the single-H100 bridge and replay traces before reporting results."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from compare_devices import identity, load, replay_contrasts
from summarize import summarize

CHECKPOINT = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"


def check_window(row, previous_end=0):
    start, end = row["start"], row["end"]
    if not previous_end <= start["monotonic_ns"] < end["monotonic_ns"]:
        raise ValueError("Measurement windows overlap or have invalid timestamps")
    for read in (start, end):
        if read["read_latency_ns"] <= 0 or not math.isfinite(read["gpu_j"]) or read["gpu_j"] < 0:
            raise ValueError("Invalid GPU counter read")
    seconds = (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
    joules = end["gpu_j"] - start["gpu_j"]
    if joules <= 0 or not math.isclose(row["seconds"], seconds) or not math.isclose(row["gpu_j"], joules):
        raise ValueError("GPU energy or duration does not agree with its counter reads")
    return end["monotonic_ns"]


def check_call(row):
    usage = row["usage"]
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise ValueError("Native token totals do not reconcile")
    if not math.isfinite(row["ttft_s"]) or row["ttft_s"] <= 0:
        raise ValueError("Invalid time to first token")


def validate(directory, archive, job_id):
    bridge_meta, *bridge = load(directory / "bridge.jsonl")
    replay_meta, *replay = load(directory / "replay.jsonl")
    version = (directory / "vllm-version.txt").read_text().strip()
    for expected_phase, meta, rows in (("bridge", bridge_meta, bridge), ("replay", replay_meta, replay)):
        if (meta["phase"], str(meta["job_id"]), meta["gpu_family"]) != (expected_phase, job_id, "H100"):
            raise ValueError("Unexpected phase, Slurm job or GPU family")
        if identity(meta) != (CHECKPOINT, REVISION):
            raise ValueError("Unexpected model checkpoint")
        expected = json.loads((directory / f"{expected_phase}-summary.json").read_text())
        if summarize([meta, *rows]) != expected or not expected["passed"]:
            raise ValueError(f"{expected_phase} traces disagree with the job summary")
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

    with archive.open(newline="", encoding="utf-8") as stream:
        [reference] = [row for row in csv.DictReader(stream) if row["gpu_type"] == "H100"
                       and row["model"] == CHECKPOINT and row["max_concurrency"] == "1"
                       and row["input_len"] == "8192" and row["completed"] == "32"]
    reference_rate = float(reference["mean_power_w"]) / float(reference["total_token_throughput"])
    bridge_result = summarize([bridge_meta, *bridge])
    new_rate = bridge_result["gpu_j_per_nominal_token"]
    return {
        "job_id": job_id, "gpu": bridge_meta["gpu"], "driver": bridge_meta["driver"],
        "model": CHECKPOINT, "revision": REVISION, "vllm_version": version,
        "measurement_boundary": "NVML GPU cumulative energy",
        "trace_sha256": {f"{phase}.jsonl": sha256((directory / f"{phase}.jsonl").read_bytes()).hexdigest()
                         for phase in ("bridge", "replay")},
        "bridge": {**bridge_result, "gpu_j": window["gpu_j"], "duration_s": window["seconds"],
                   "archived_gpu_j_per_nominal_token": reference_rate,
                   "archived_median_ttft_s": float(reference["p50_ttft_ms"]) / 1000,
                   "relative_difference_in_j_per_nominal_token": new_rate / reference_rate - 1},
        "replay": {"windows": len(replay), "paired_blocks": 3, "minimum_warm_reuse_fraction": min(warm_reuse),
                   "median_warm_reuse_fraction": median(warm_reuse), **contrasts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path, help="Archived local_serving_cells.csv")
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory, args.archive, args.job_id), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
