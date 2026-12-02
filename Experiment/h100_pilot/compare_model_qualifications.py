#!/usr/bin/env python3
"""Compare the same fixed-length serving qualification across three GPUs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from compare_devices import load
from validate_serving_run import validate_traces

DEVICE_NAMES = {
    "A100": "NVIDIA A100-SXM4-80GB",
    "H100": "NVIDIA H100 80GB HBM3",
    "H200": "NVIDIA H200",
}


def report(directory, job_id, family, model, revision):
    result = validate_traces(directory, job_id, family, model, revision)
    with (directory / "bridge.jsonl").open(encoding="utf-8") as source:
        bridge_meta = json.loads(next(source))
    replay_meta, *replay = load(directory / "replay.jsonl")
    if result["gpu"] != DEVICE_NAMES[family] or replay_meta["gpu"] != result["gpu"]:
        raise ValueError(f"Unexpected GPU SKU in {directory}")
    for key in ("gpu_memory_bytes", "gpu_power_limit_w", "condition_seed", "whole_node_available"):
        if bridge_meta[key] != replay_meta[key]:
            raise ValueError(f"GPU or measurement metadata changed ({key}) in {directory}")
    if bridge_meta["whole_node_available"]:
        raise ValueError(f"Expected the GPU-only measurement boundary in {directory}")

    schedule = [(row["block"], row["index"], row["prompt"], row["output"], row["cache"]) for row in replay]
    design = [bridge_meta["condition_seed"], schedule]
    log = (directory / "vllm.log").read_text(encoding="utf-8", errors="replace")
    if not re.search(r"\bmax_seq_len=16384\b", log):
        raise ValueError(f"The engine did not confirm a 16,384-token context in {directory}")
    attention = sorted(set(re.findall(r"Using (\w+) attention backend", log)))
    mxfp4 = sorted(set(re.findall(r"Using '([^']+)' Mxfp4 MoE backend", log)))
    if not attention or (model == "openai/gpt-oss-20b" and not mxfp4):
        raise ValueError(f"No selected runtime backend recorded in {directory}")

    contrasts = result["replay"]["cold_minus_warm_gpu_j"]
    energy_differences = [value for cell in contrasts for value in cell["paired_block_values"]]
    result.update(
        gpu_family=family,
        gpu_memory_bytes=bridge_meta["gpu_memory_bytes"],
        gpu_power_limit_w=bridge_meta["gpu_power_limit_w"],
        condition_seed=bridge_meta["condition_seed"],
        replay_design_sha256=sha256(json.dumps(design).encode()).hexdigest(),
        attention_backends=attention,
        mxfp4_moe_backends=mxfp4,
        runtime_log_sha256=sha256((directory / "vllm.log").read_bytes()).hexdigest(),
    )
    result["replay"].update(
        pairs_with_lower_warm_energy=sum(value > 0 for value in energy_differences),
        cold_warm_pairs=len(energy_differences),
        median_gpu_j=[
            {"prompt": prompt, "output": output, "cache": cache,
             "gpu_j": median(row["gpu_j"] for row in replay
                             if (row["prompt"], row["output"], row["cache"]) == (prompt, output, cache))}
            for prompt in (2048, 8192) for output in (64, 256, 1024) for cache in ("cold", "warm")
        ],
    )
    return result


def compare(directories, job_ids, model, revision):
    reports = [report(path, job, family, model, revision)
               for path, job, family in zip(directories, job_ids, DEVICE_NAMES)]
    if len({row["replay_design_sha256"] for row in reports}) != 1:
        raise ValueError("The request seed or replay order differs across GPUs")
    baseline = reports[0]["bridge"]
    for row in reports:
        bridge = row["bridge"]
        row["bridge_ratio_to_a100"] = {key: bridge[key] / baseline[key]
                                       for key in ("gpu_j_per_nominal_token", "median_ttft_s")}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs=3, metavar="RUN", help="A100, H100, and H200 in that order")
    parser.add_argument("--job-ids", nargs=3, required=True, help="Expected Slurm IDs in the same order")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.directories, args.job_ids, args.model, args.revision), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
