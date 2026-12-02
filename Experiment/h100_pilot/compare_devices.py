#!/usr/bin/env python3
"""Summarize matched Sherlock device runs within one pinned checkpoint."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

from summarize import check_call, check_window, summarize

SEEDS = (101, 202, 303)


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def identity(metadata):
    return metadata["model"], metadata["model_revision"]


def read_stage(directory, name):
    records = load(directory / f"{name}.jsonl")
    checked = summarize(records)
    recorded = json.loads((directory / f"{name}-summary.json").read_text(encoding="utf-8"))
    if checked != recorded or not checked["passed"]:
        raise ValueError(f"{name} trace disagrees with its completed summary in {directory}")
    return records[0], records[1:], checked


def replay_contrasts(rows):
    energy = {}
    for row in rows:
        value = row["gpu_j"]
        p, o, c = row["prompt"], row["output"], row["cache"]
        usage = row["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Replay energy must be finite and positive")
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (p, o):
            raise ValueError("Replay usage disagrees with the requested shape")
        if (c == "warm" and not (cached is not None and .8 * p <= cached <= p)
                or c == "cold" and cached not in (None, 0)):
            raise ValueError("Replay cache evidence disagrees with the condition")
        energy[row["block"], p, o, c] = value

    return {
        "cold_minus_warm_gpu_j": [
            {"prompt": p, "output": o, "paired_block_values": [
                energy[b, p, o, "cold"] - energy[b, p, o, "warm"] for b in range(3)]}
            for p in (2048, 8192) for o in (64, 256, 1024)],
        "incremental_gpu_j_per_output_token": [
            {"prompt": p, "cache": c, "output_low": low, "output_high": high,
             "paired_block_values": [
                 (energy[b, p, high, c] - energy[b, p, low, c]) / (high - low) for b in range(3)]}
            for p in (2048, 8192) for c in ("cold", "warm")
            for low, high in ((64, 256), (256, 1024))],
    }


def report(directory):
    bridges = []
    ttft = []
    metadata, replay, _ = read_stage(directory, "replay")
    if metadata["phase"] != "replay":
        raise ValueError(f"Unexpected replay phase in {directory}")
    previous_end = 0
    for seed in SEEDS:
        meta, requests, checked = read_stage(directory, f"bridge-{seed}")
        if meta["phase"] != "bridge" or meta["condition_seed"] != seed or identity(meta) != identity(metadata):
            raise ValueError(f"Bridge seed or checkpoint mismatch in {directory}")
        same_run = ("gpu_uuid", "driver", "job_id", "gpu_family", "whole_node_available")
        if any(meta[field] != metadata[field] for field in same_run):
            raise ValueError(f"Device, meter boundary or run changed within {directory}")
        *calls, window = requests
        if [row["index"] for row in calls] != list(range(32)) or window["kind"] != "bridge_window":
            raise ValueError(f"Bridge calls are incomplete or out of order in {directory}")
        previous_end = check_window(window, previous_end)
        for call in calls:
            check_call(call)
        block_ttft = [row["ttft_s"] for row in calls]
        if sum(block_ttft) > window["seconds"]:
            raise ValueError(f"Bridge latencies exceed their serial measurement window in {directory}")
        bridges.append(checked)
        ttft.extend(block_ttft)

    design = []
    for index, row in enumerate(replay):
        if row["kind"] != "replay" or (row["block"], row["index"]) != divmod(index, 12):
            raise ValueError(f"Unexpected replay block or order in {directory}")
        previous_end = check_window(row, previous_end)
        check_call(row)
        if row["ttft_s"] > row["seconds"]:
            raise ValueError(f"Replay latency exceeds its measurement window in {directory}")
        design.append((row["block"], row["index"], row["prompt"], row["output"], row["cache"]))
    version = (directory / "vllm-version.txt").read_text(encoding="utf-8").strip()
    return {
        "job_id": metadata["job_id"], "device": metadata["gpu"],
        "gpu_family": metadata["gpu_family"], "node_meter_available": metadata["whole_node_available"],
        "memory_bytes": metadata["gpu_memory_bytes"], "power_limit_w": metadata["gpu_power_limit_w"],
        "driver": metadata["driver"], "model": metadata["model"],
        "model_revision": metadata["model_revision"], "vllm_version": version,
        "bridge_seeds": SEEDS, "bridge_requests": len(ttft), "replay_windows": len(replay),
        "replay_design_sha256": sha256(json.dumps([metadata["condition_seed"], design]).encode()).hexdigest(),
        "trace_sha256": {f"{name}.jsonl": sha256((directory / f"{name}.jsonl").read_bytes()).hexdigest()
                         for name in (*(f"bridge-{seed}" for seed in SEEDS), "replay")},
        "bridge_gpu_j_per_nominal_token": [row["gpu_j_per_nominal_token"] for row in bridges],
        "median_bridge_ttft_s": statistics.median(ttft),
        "p95_bridge_ttft_s": sorted(ttft)[math.ceil(.95 * len(ttft)) - 1],
        "replay_contrasts": replay_contrasts(replay),
        "replay_gpu_j": [
            {"prompt": p, "output": o, "cache": c,
             "median": statistics.median(row["gpu_j"] for row in replay
                                         if (row["prompt"], row["output"], row["cache"]) == (p, o, c))}
            for p in (2048, 8192) for o in (64, 256, 1024) for c in ("cold", "warm")],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directories", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [report(run) for run in args.run_directories]
    variants = {(r["model"], r["model_revision"], r["vllm_version"]) for r in reports}
    if len(variants) != 1:
        raise ValueError("Summarize each model revision and vLLM version separately")
    if len({report["replay_design_sha256"] for report in reports}) != 1:
        raise ValueError("Replay seed or condition order differs across allocations")
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
