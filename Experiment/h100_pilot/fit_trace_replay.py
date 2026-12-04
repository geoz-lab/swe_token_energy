#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6", "scipy==1.16.3"]
# ///
"""Fit request energy from replay and diagnose transfer within calibration repositories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.optimize import nnls

from analyze_attempts import ARCHIVE_J_PER_TOKEN
from trace_replay import build_manifest, validate

FEATURES = {
    "scalar": ("nominal_tokens",),
    "phase_separated": ("fresh_input", "reused_input", "generated"),
    "context_aware": ("intercept", "fresh_input", "reused_input", "generated", "decode_context_8192"),
}


def feature_row(row):
    p, c, d = (row[field] for field in ("prompt", "cached", "output"))
    return {"nominal_tokens": p + d, "intercept": 1, "fresh_input": p - c, "reused_input": c,
            "generated": d, "decode_context_8192": d * (p + d / 2) / 8192}


def matrix(rows, names):
    return np.asarray([[features[name] for name in names] for features in map(feature_row, rows)])


def fit(rows):
    y = np.asarray([row["gpu_j"] for row in rows])
    models = {"archived_scalar": {"nominal_tokens": ARCHIVE_J_PER_TOKEN}}
    for model, features in FEATURES.items():
        x = matrix(rows, features)
        scale = np.linalg.norm(x, axis=0)
        if np.any(scale == 0) or np.linalg.matrix_rank(x / scale) != len(features):
            raise ValueError(f"Calibrated features lack support for {model}")
        coefficients, _ = nnls(x / scale, y)
        models[model] = dict(zip(features, (coefficients / scale).tolist()))
    return models


def prediction(rows, coefficients):
    weights = np.asarray(list(coefficients.values()))
    return np.sum(matrix(rows, coefficients) * weights, axis=1).tolist()


def source_rows(shapes, source, replay_revision):
    records = {}
    for issue in sorted({row["issue"] for row in shapes}):
        attempt = json.loads((source / issue / "attempt.jsonl").read_text(encoding="utf-8"))
        if attempt["model_revision"] != replay_revision or "H100" not in attempt["gpu"]:
            raise ValueError("The replay checkpoint or GPU type differs from the source")
        records[issue] = attempt
    rows = [{**row, "gpu_j": records[row["issue"]]["calls"][row["request"] - 1]["gpu_j"]}
            for row in shapes]
    for issue, attempt in records.items():
        logged = [json.loads(line) for line in (source / issue / "calls.jsonl").read_text().splitlines()]
        if logged != attempt["calls"]:
            raise ValueError(f"Source call receipts disagree for {issue}")
    return rows, sum(row["gpu_policy_j"] for row in records.values())


def cross_validate(replay_rows, actual_rows):
    repositories = sorted({row["repo"] for row in actual_rows})
    errors = {model: [] for model in ("archived_scalar", *FEATURES)}
    totals = {model: {} for model in errors}
    for repo in repositories:
        train = [row for row in replay_rows if row["repo"] != repo]
        test_replay = [row for row in replay_rows if row["repo"] == repo]
        test_actual = [row for row in actual_rows if row["repo"] == repo]
        for model, coefficients in fit(train).items():
            errors[model].extend(abs(estimate - row["gpu_j"])
                                 for row, estimate in zip(test_replay, prediction(test_replay, coefficients)))
            for row, estimate in zip(test_actual, prediction(test_actual, coefficients)):
                group = totals[model].setdefault(row["issue"], {"observed_j": 0.0, "predicted_j": 0.0})
                group["observed_j"] += row["gpu_j"]
                group["predicted_j"] += estimate
    result = {}
    for model, groups in totals.items():
        pairs = list(groups.values())
        observed = sum(p["observed_j"] for p in pairs)
        predicted = sum(p["predicted_j"] for p in pairs)
        result[model] = {"replay_request_mae_j": mean(errors[model]),
                         "source_attempt_mae_wh": mean(abs(p["predicted_j"] - p["observed_j"]) for p in pairs) / 3600,
                         "source_signed_bias": (predicted - observed) / observed,
                         "source_predicted_wh": predicted / 3600,
                         "source_attempts": groups}
    return {"groups": repositories, "metrics": result}


def summarize(directory, source):
    manifest_path = directory / "trace-manifest.json"
    trace_path = directory / "trace-replay.jsonl"
    manifest = json.loads(manifest_path.read_text())
    if manifest != build_manifest(source):
        raise ValueError("Replay manifest does not reproduce from the calibration source")
    meta, data = validate(trace_path, manifest_path)
    actual, policy_j = source_rows(manifest["shapes"], source, meta["revision"])
    runtime = (directory / "vllm-version.txt").read_text().strip()
    if runtime != (source / "vllm-version.txt").read_text().strip():
        raise ValueError("Replay and source used different vLLM versions")
    final = fit(data)
    measured = {(row["issue"], row["request"], row["block"], row["cached"]): row["gpu_j"] for row in data}
    paired = [measured[row["issue"], row["request"], row["block"], 0] - row["gpu_j"]
              for row in data if row["cached"]]
    matched = [measured[row["issue"], row["request"], block, row["cached"]]
               for row in actual for block in range(manifest["blocks"])]
    observed_j = sum(row["gpu_j"] for row in actual)
    fixed_j = sum(prediction(actual, final["archived_scalar"]))
    return {
        "boundary": "gross GPU board energy within each model request",
        "source_job": manifest["source_job"], "replay_job": meta["job_id"],
        "model": meta["model"], "revision": meta["revision"], "gpu": meta["device"],
        "driver": meta["driver"], "gpu_power_limit_w": meta["power_limit_w"],
        "vllm_version": runtime,
        "trace_sha256": sha256(trace_path.read_bytes()).hexdigest(),
        "manifest_sha256": meta["manifest_sha256"],
        "source_requests": len(actual), "source_issues": len({row["issue"] for row in actual}),
        "replay_windows": len(data), "replay_blocks": manifest["blocks"], "paired_cache_windows": len(paired),
        "warm_lower_energy_pairs": sum(value > 0 for value in paired),
        "median_cold_minus_reused_j": median(paired),
        "matched_shape_replay_wh_per_block": sum(matched) / (manifest["blocks"] * 3600),
        "source_request_wh": observed_j / 3600, "source_policy_wh": policy_j / 3600,
        "archived_scalar_wh": fixed_j / 3600, "archived_to_observed_ratio": fixed_j / observed_j,
        "gpu_j_all_replay_windows": sum(row["gpu_j"] for row in data),
        "final_coefficients_j": final, "calibration_cross_validation": cross_validate(data, actual),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.replay, args.source), indent=2, allow_nan=False))
