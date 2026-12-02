#!/usr/bin/env python3
"""Validate pilot measurements and summarize a complete Slurm run."""

import argparse
import json
import math
from pathlib import Path
import statistics


def check_window(row, previous_end=0, *, allow_zero=False):
    start, end = row["start"], row["end"]
    if not previous_end <= start["monotonic_ns"] < end["monotonic_ns"]:
        raise ValueError("Measurement windows overlap or have invalid timestamps")
    for read in (start, end):
        if read["read_latency_ns"] <= 0 or not math.isfinite(read["gpu_j"]) or read["gpu_j"] < 0:
            raise ValueError("Invalid GPU counter read")
    seconds = (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
    joules = end["gpu_j"] - start["gpu_j"]
    if (joules < 0 or (joules == 0 and not allow_zero)
            or not math.isclose(row["seconds"], seconds) or not math.isclose(row["gpu_j"], joules)):
        raise ValueError("GPU energy or duration does not agree with its counter reads")
    return end["monotonic_ns"]


def check_call(row):
    usage = row["usage"]
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise ValueError("Native token totals do not reconcile")
    if not math.isfinite(row["ttft_s"]) or row["ttft_s"] <= 0:
        raise ValueError("Invalid time to first token")


def median(values):
    values = list(values)
    return statistics.median(values) if values else None


def summarize(records):
    meta, *rows = records
    if meta.get("kind") != "metadata":
        raise ValueError("Expected exactly one leading metadata row")
    phase = meta["phase"]
    result = {"phase": phase, "job_id": meta["job_id"], "gpu": meta["gpu"],
              "whole_node_available": meta["whole_node_available"]}
    if phase == "telemetry":
        blocks = {}
        for row in rows:
            if row["kind"] != "telemetry" or row["load"] not in ("idle", "active"):
                raise ValueError("Unexpected telemetry row")
            key = (row["block"], row["load"])
            if key in blocks:
                raise ValueError("Duplicate telemetry window")
            blocks[key] = row
        paired = set(block for block, _ in blocks)
        if len(paired) != 5 or len(blocks) != 10:
            raise ValueError("Expected five complete idle/active blocks")

        def watts(block, load, unit):
            row = blocks[(block, load)]
            return row[unit] / row["seconds"]

        idle = [watts(i, "idle", "gpu_j") for i in paired]
        active = [watts(i, "active", "gpu_j") for i in paired]
        result.update(
            paired_blocks=len(paired), median_idle_gpu_w=median(idle),
            median_active_gpu_w=median(active), median_gpu_delta_w=median(a - b for a, b in zip(active, idle)),
            passed=all(a > b for a, b in zip(active, idle)) and median(active) >= 1.1 * median(idle),
        )
        if meta["whole_node_available"]:
            node_idle = [watts(i, "idle", "node_j") for i in paired]
            node_active = [watts(i, "active", "node_j") for i in paired]
            result.update(median_idle_node_w=median(node_idle), median_active_node_w=median(node_active),
                          node_signal_passed=all(a > b for a, b in zip(node_active, node_idle)))
            result["passed"] = result["passed"] and result["node_signal_passed"]
    elif phase == "bridge":
        signals = [row for row in rows if row["kind"] == "bridge_window"]
        calls = [row for row in rows if row["kind"] == "bridge_call"]
        if len(signals) != 1 or len(calls) != 32 or signals[0]["requests"] != len(calls):
            raise ValueError("Expected all 32 bridge calls and one same-window energy record")
        totals = [row["usage"] for row in calls]
        if any((row["prompt_tokens"], row["completion_tokens"]) != (8192, 1024) for row in totals):
            raise ValueError("Unexpected bridge token shape")
        signal = signals[0]
        nominal = sum(row["prompt_tokens"] + row["completion_tokens"] for row in totals)
        result.update(requests=len(calls), nominal_tokens=nominal,
                      gpu_j_per_nominal_token=signal["gpu_j"] / nominal,
                      node_j_per_nominal_token=(signal["node_j"] / nominal
                                                if signal["node_j"] is not None else None),
                      median_ttft_s=median(row["ttft_s"] for row in calls), passed=True)
    elif phase == "replay":
        conditions = {(i, p, o, c) for i in range(3) for p in (2048, 8192)
                      for o in (64, 256, 1024) for c in ("cold", "warm")}
        if len(rows) != len(conditions) or {
            (r["block"], r["prompt"], r["output"], r["cache"]) for r in rows
        } != conditions:
            raise ValueError("Expected all 36 randomized replay windows")
        result.update(windows=len(rows), passed=True)
    else:
        raise ValueError(f"Unknown phase: {phase}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as stream:
        result = summarize([json.loads(line) for line in stream])
    with args.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
