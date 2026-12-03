#!/usr/bin/env python3
"""Render the single-block serving rows of Table 2 from validated traces."""

import argparse
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median

from compare_devices import read_stage
from summarize import check_call

DIRECTORIES = {
    ("openai/gpt-oss-20b", "A100"): "54450217",
    ("openai/gpt-oss-20b", "H100"): "54456311-gpt-oss",
    ("openai/gpt-oss-20b", "H200"): "54456310-gpt-oss",
    ("mistralai/Devstral-Small-2507", "A100"): "54450222",
    ("mistralai/Devstral-Small-2507", "H100"): "54456311-devstral",
    ("mistralai/Devstral-Small-2507", "H200"): "54456310-devstral",
}
LABELS = {
    "openai/gpt-oss-20b": "GPT-OSS-20B, MXFP4",
    "mistralai/Devstral-Small-2507": "Devstral Small, BF16",
}


def render(source, runs):
    series = json.loads(source.read_text())
    lines = [r"\newcommand{\MatchedAdditionalRows}{%"]
    for checkpoint, label in LABELS.items():
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{4}{@{}l}{\textit{" + label + r"}}\\")
        entries = {row["gpu_family"]: row for row in series[checkpoint]}
        for gpu in ("A100", "H100", "H200"):
            meta, records, summary = read_stage(runs / DIRECTORIES[checkpoint, gpu], "bridge")
            if ((meta["model"], meta["gpu_family"]) != (checkpoint, gpu)
                    or any(entries[gpu]["bridge"].get(key) != value for key, value in summary.items())):
                raise ValueError(f"Summary and original bridge disagree for {label}, {gpu}")
            requests = [r for r in records if r["kind"] == "bridge_call"]
            for request in requests:
                check_call(request)
            latencies = sorted(row["ttft_s"] for row in requests)
            if len(latencies) != 32 or not isclose(median(latencies), summary["median_ttft_s"]):
                raise ValueError(f"Incomplete request latencies for {label}, {gpu}")
            tail = latencies[ceil(.95 * len(latencies)) - 1] * 1000
            lines.append(f"{gpu} & {summary['gpu_j_per_nominal_token']:.4f} & "
                         f"{median(latencies) * 1000:.1f} & {tail:.1f} " + r"\\")
    return "\n".join([*lines, "}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.summary, args.runs))
