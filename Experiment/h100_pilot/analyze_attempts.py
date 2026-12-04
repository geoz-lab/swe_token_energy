#!/usr/bin/env python3
"""Generate the registered attempt order or analyze a complete, independently graded cohort."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import sys

MANIFEST = Path(__file__).with_name("tasks.csv")
SEEDS = (101, 202)
ORDER_SEED = 20261201
ARCHIVE_J_PER_TOKEN = 326.0 / 1642.393366136234
POLICY_OUTCOMES = {"accepted", "rejected", "empty_patch", "agent_timeout", "budget_stop"}


def assignments():
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    phases = {split: [row for row in rows if row["split"] == split]
              for split in ("calibration", "evaluation")}
    calibration, evaluation = phases.values()
    if len(calibration) != 8 or len(evaluation) != 24 or len(rows) != 32:
        raise ValueError("The manifest must have eight calibration and 24 evaluation issues")
    if len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate issue in manifest")
    if {row["repo"] for row in calibration} & {row["repo"] for row in evaluation}:
        raise ValueError("Calibration and evaluation repositories overlap")
    rng = random.Random(ORDER_SEED)
    for cohort in phases.values():
        for seed in SEEDS:
            ordered = cohort.copy()
            rng.shuffle(ordered)
            for order, row in enumerate(ordered, 1):
                yield {**row, "seed": seed, "order": order,
                       "attempt_id": f'{row["instance_id"]}:{seed}'}


def numeric(value, name, allow_zero=False):
    if (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
            or value < 0 or (not allow_zero and value == 0)):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def features(record):
    prompt_sum = decode_sum = cache_sum = context = 0
    for call in record["calls"]:
        if call.get("prompt_tokens") is None or call.get("completion_tokens") is None:
            return None
        prompt = numeric(call["prompt_tokens"], "prompt_tokens")
        decoded = numeric(call["completion_tokens"], "completion_tokens", allow_zero=True)
        cache = call.get("cached_tokens")
        if cache is None:
            return None
        cache = numeric(cache, "cached_tokens", allow_zero=True)
        if cache > prompt:
            raise ValueError("Cached input exceeds total prompt input")
        prompt_sum += prompt
        decode_sum += decoded
        cache_sum += cache
        context += decoded * (prompt + decoded / 2) / 8192
    if not prompt_sum:
        return None
    return (prompt_sum + decode_sum, prompt_sum - cache_sum, cache_sum,
            decode_sum, context, len(record["calls"]))


def quantiles(samples):
    values = sorted(samples)
    return [values[math.floor(.025 * (len(values) - 1))],
            values[math.ceil(.975 * (len(values) - 1))]]


def error_report(data, boundary):
    import numpy as np

    key = boundary + "_request_j"
    panels = {}
    for split in ("calibration", "evaluation"):
        complete = []
        for row in data:
            if row["split"] == split and row.get(key) is not None:
                inputs = features(row)
                if inputs is not None:
                    complete.append((row, inputs, numeric(row[key], key) / 3600))
        panels[split] = complete
    cal, held = panels.values()
    result = {"calibration_covered": len(cal), "evaluation_covered": len(held)}
    if len(cal) < 12 or len(held) < 40 or len({row["instance_id"] for row, _, _ in held}) < 20:
        return result

    train = np.asarray([x for _, x, _ in cal], dtype=float)
    training_wh = np.asarray([y for _, _, y in cal], dtype=float)
    test = np.asarray([x for _, x, _ in held], dtype=float)
    observed = np.asarray([y for _, _, y in held], dtype=float)
    ratio = 1 if boundary == "gpu" else 1.2
    predictions = {"archive": test[:, 0] * ARCHIVE_J_PER_TOKEN * ratio / 3600}

    for name, columns in (("phase_separated", slice(1, 4)), ("context_aware", slice(1, 6))):
        matrix = train[:, columns]
        if np.linalg.matrix_rank(matrix) == matrix.shape[1]:
            coeffs = np.linalg.lstsq(matrix, training_wh, rcond=None)[0]
            predictions[name] = np.maximum(0.0, test[:, columns] @ coeffs)

    cohort = {}
    for index, (row, _, _) in enumerate(held):
        cohort.setdefault(row["instance_id"], []).append(index)
    errors = {name: values - observed for name, values in predictions.items()}
    base = np.abs(errors["archive"])
    clusters = list(cohort.values())
    rng = random.Random(ORDER_SEED)
    boot = [[index for cluster in rng.choices(clusters, k=len(clusters)) for index in cluster]
            for _ in range(2000)]
    for name, delta in errors.items():
        absolute = np.abs(delta)
        signed = float(delta.sum() / observed.sum())
        improvement = 1 - float(absolute.mean() / base.mean()) if base.mean() else None
        difference = quantiles([float((base[idx] - absolute[idx]).mean()) for idx in boot])
        selected = name != "archive" and improvement is not None and improvement >= .2
        result[name] = {"mae_wh": float(absolute.mean()), "normalized_signed_bias": signed,
                        "relative_mae_improvement": improvement, "paired_mae_gain_wh_ci95": difference,
                        "passes_improvement_gate": selected and abs(signed) <= .15 and difference[0] > 0}
    return result


def report(path):
    expected = {row["attempt_id"]: row for row in assignments()}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["attempt_id"]
            if key in records or key not in expected or row["outcome"] not in POLICY_OUTCOMES:
                raise ValueError(f"Invalid, duplicate, or unassigned policy record: {key}")
            if row.get("gpu_policy_j") is not None:
                numeric(row["gpu_policy_j"], "gpu_policy_j")
            if row.get("node_policy_j") is not None:
                numeric(row["node_policy_j"], "node_policy_j")
            records[key] = {**row, **expected[key]}
    if records.keys() != expected.keys():
        raise ValueError(f"Missing policy records: {sorted(expected.keys() - records.keys())}")
    data = list(records.values())
    held = [row for row in data if row["split"] == "evaluation"]
    accepted = [row for row in held if row["outcome"] == "accepted"]
    covered = len({row["instance_id"] for row in accepted})
    result = {"manifest_sha256": sha256(MANIFEST.read_bytes()).hexdigest(),
              "input_sha256": sha256(path.read_bytes()).hexdigest(),
              "held_out_executions": len(held), "accepted_executions": len(accepted),
              "unique_accepted_issues": covered, "acceptance_rate": len(accepted) / len(held),
              "wh_per_success_precision_gate": len(accepted) >= 12 and covered >= 8}
    clusters = {}
    for row in held:
        clusters.setdefault(row["instance_id"], []).append(row)
    rng = random.Random(ORDER_SEED)
    bootstrap = [[row for task_rows in rng.choices(list(clusters.values()), k=len(clusters))
                  for row in task_rows] for _ in range(2000)]
    result["acceptance_ci95"] = quantiles([
        sum(row["outcome"] == "accepted" for row in sample) / len(sample) for sample in bootstrap])
    for boundary in ("gpu", "node"):
        key = boundary + "_policy_j"
        results = result[boundary] = {"prediction": error_report(data, boundary)}
        if all(row.get(key) is not None for row in held):
            results["mean_policy_wh"] = statistics.mean(row[key] for row in held) / 3600
            results["wh_per_success"] = sum(row[key] for row in held) / len(accepted) / 3600 if accepted else None
            if result["wh_per_success_precision_gate"]:
                success_draws = [
                    sum(row[key] for row in sample) / count / 3600 for sample in bootstrap
                    if (count := sum(row["outcome"] == "accepted" for row in sample))
                ]
                results["wh_per_success_ci95"] = quantiles(success_draws)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path,
                        help="Omit to emit the registered order; supply a graded JSONL ledger to evaluate")
    args = parser.parse_args()
    if args.records is None:
        rows = list(assignments())
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    else:
        print(json.dumps(report(args.records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
