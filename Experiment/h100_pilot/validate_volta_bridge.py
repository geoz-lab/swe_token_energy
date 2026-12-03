#!/usr/bin/env python3
"""Validate the pinned FP16 bridge independently of the BF16 Table 2 panel."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

from compare_devices import SEEDS, identity, read_stage
from fp16_bridge import GPU_MEMORY_GB
from summarize import check_call, check_window

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"


def report(directory):
    runtime = json.loads((directory / "runtime.json").read_text())
    expected = ("4.52.3", "eager", "float16", MODEL, False, 512, 1)
    keys = ("transformers", "attention_backend", "dtype", "checkpoint", "prefix_caching",
            "prefill_chunk", "max_num_seqs")
    if tuple(runtime[key] for key in keys) != expected:
        raise ValueError(f"Unexpected runtime configuration in {directory}")
    metadata = None
    previous_end = 0
    values, times, windows, caches, trace_hashes = [], [], [], [], {}
    for seed in SEEDS:
        name = f"bridge-{seed}"
        meta, rows, checked = read_stage(directory, name)
        if (identity(meta) != (MODEL, REVISION) or meta["condition_seed"] != seed
                or meta["phase"] != "bridge" or meta["gpu_family"] not in GPU_MEMORY_GB
                or meta["gpu_memory_bytes"] < (GPU_MEMORY_GB[meta["gpu_family"]] - 4) * 2**30):
            raise ValueError(f"Unexpected bridge protocol in {directory}")
        if metadata is not None and any(meta[key] != metadata[key] for key in (
                "gpu_uuid", "gpu_family", "driver", "job_id", "gpu_power_limit_w")):
            raise ValueError(f"Allocation changed across bridge blocks in {directory}")
        metadata = meta
        *requests, window = rows
        if [r["index"] for r in requests] != list(range(32)) or window["kind"] != "bridge_window":
            raise ValueError(f"Incomplete block {seed} in {directory}")
        previous_end = check_window(window, previous_end)
        for row in requests:
            check_call(row)
            cached = (row["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
            if type(cached) is not int or cached != 0:
                raise ValueError(f"Unexpected prefix reuse in {directory}")
            caches.append(cached)
        latencies = [row["ttft_s"] for row in requests]
        if sum(latencies) > window["seconds"]:
            raise ValueError(f"Serial TTFT exceeds the metering window in {directory}")
        times.extend(latencies)
        values.append(checked["gpu_j_per_nominal_token"])
        windows.append({"seconds": window["seconds"], "joules": window["gpu_j"]})
        trace_hashes[name] = sha256((directory / f"{name}.jsonl").read_bytes()).hexdigest()
    return {"device": metadata["gpu"], "family": metadata["gpu_family"], "driver": metadata["driver"],
            "power_limit_w": metadata["gpu_power_limit_w"], "job_id": metadata["job_id"],
            "runtime": runtime, "trace_sha256": trace_hashes, "requests": len(times),
            "requests_with_cache_accounting": len(caches), "median_cached_tokens": median(caches) if caches else None,
            "gpu_j_per_nominal_token": values, "window_ledger": windows,
            "p50_ttft_ms": 1000 * median(times), "p95_ttft_ms": 1000 * sorted(times)[ceil(.95 * len(times)) - 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    results = [report(run) for run in args.runs]
    group = lambda item: tuple(item["runtime"][key] for key in ("torch", "cuda", "transformers"))
    if len({group(result) for result in results}) != 1:
        raise ValueError("Software runtime changed between GPUs")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
