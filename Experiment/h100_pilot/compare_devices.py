#!/usr/bin/env python3
"""Summarize matched Sherlock device runs within one pinned checkpoint."""

import argparse
import json
import math
from pathlib import Path
import statistics

from summarize import summarize

SEEDS = (101, 202, 303)


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def identity(metadata):
    return metadata["model"], metadata["model_revision"]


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
    metadata, *replay = load(directory / "replay.jsonl")
    if not summarize([metadata, *replay])["passed"]:
        raise ValueError("Incomplete replay")
    for seed in SEEDS:
        meta, *requests = load(directory / f"bridge-{seed}.jsonl")
        if meta["condition_seed"] != seed or identity(meta) != identity(metadata):
            raise ValueError(f"Bridge seed or checkpoint mismatch in {directory}")
        if meta["gpu_uuid"] != metadata["gpu_uuid"] or meta["driver"] != metadata["driver"]:
            raise ValueError(f"Device or driver changed within {directory}")
        bridges.append(summarize([meta, *requests]))
        ttft.extend(row["ttft_s"] for row in requests if row["kind"] == "bridge_call")
    if len(ttft) != 96:
        raise ValueError("Expected 96 TTFT measurements")
    version = (directory / "vllm-version.txt").read_text(encoding="utf-8").strip()
    return {
        "job_id": metadata["job_id"], "device": metadata["gpu"],
        "memory_bytes": metadata["gpu_memory_bytes"], "power_limit_w": metadata["gpu_power_limit_w"],
        "driver": metadata["driver"], "model": metadata["model"],
        "model_revision": metadata["model_revision"], "vllm_version": version,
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
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
