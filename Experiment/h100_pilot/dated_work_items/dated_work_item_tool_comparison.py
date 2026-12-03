#!/usr/bin/env python3
"""Validate the paired coding rerun and emit policy-conditioned Monte Carlo inputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from dated_work_item_distribution import (
    CATEGORIES, FIELDS, MODEL_LABELS, attempt, collect, digest, load, repo_bootstrap,
    stats, summarize, usage,
)

NATIVE_POLICY = "native-shell-v2"
LEGACY_POLICY = "fenced-shell-v1"
SAMPLE_FIELDS = ("id", "category", "repo", "model", *FIELDS, "accepted", "outcome", "output_cap_finish")


def failure_group(row):
    if not row["complete"]:
        return "incomplete"
    if row["outcome"] != "no_submission":
        return row["outcome"]
    return {"RepeatedFormatError": "tool_format", "LimitsExceeded": "policy_limit",
            "TimeExceeded": "wall_limit"}.get(row["state"], "no_submission")


def comparison(left, right):
    before = {(r["id"], r["model"]): r for r in left}
    after = {(r["id"], r["model"]): r for r in right}
    if before.keys() != after.keys():
        raise ValueError("The two interfaces must have the same assigned case/model pairs")
    paired = [(before[key], after[key]) for key in before if before[key]["complete"] and after[key]["complete"]
              and before[key]["returned_model"] == after[key]["returned_model"]]
    if any(x["usage_sha256"] == y["usage_sha256"] for x, y in paired):
        raise ValueError("The two interfaces share a native trace")
    deltas = {field: median(y[field] - x[field] for x, y in paired) if paired else None for field in FIELDS}
    matched_before, matched_after = ([pair[index] for pair in paired] for index in (0, 1))

    def round_summary(rows, matched):
        return {**stats(rows), "failure_groups": dict(Counter(failure_group(r) for r in rows)),
                "tasks_with_acceptance": len({r["id"] for r in rows if r["accepted"]}),
                "matched": stats(matched)}

    return {"pairs": len(paired), LEGACY_POLICY: round_summary(left, matched_before),
            NATIVE_POLICY: round_summary(right, matched_after), "median_paired_delta": deltas,
            "new_acceptances": sum(not x["accepted"] and y["accepted"] for x, y in paired),
            "lost_acceptances": sum(x["accepted"] and not y["accepted"] for x, y in paired)}


def validate_rerun(root, folder, assignments):
    frozen = load(folder / "freeze-native-tools.json")
    patch_cases = {task: case for task, case in assignments.items() if case["mode"] == "patch"}
    if frozen["policy"] != NATIVE_POLICY or tuple(frozen["models"]) != tuple(MODEL_LABELS):
        raise ValueError("Rerun policy or model panel mismatch")
    if set(frozen["cases"]) != patch_cases.keys():
        raise ValueError("Rerun task panel mismatch")
    for task, hashes in frozen["cases"].items():
        for name, expected in hashes.items():
            if name != "base.tar.gz" and digest(root / "cases" / task / name) != expected:
                raise ValueError(f"Rerun fixture mismatch for {task}, {name}")
        receipt = load(root / "baselines" / task / "summary.json")
        if receipt["base_tar_sha256"] != hashes["base.tar.gz"]:
            raise ValueError(f"Rerun base mismatch for {task}")
    rows = []
    for case in patch_cases.values():
        for model in MODEL_LABELS:
            run = folder / "runs" / f"{case['id']}---{model}"
            receipt = load(run / "summary.json")
            row = attempt(root, case, model, {}, run_directory=folder / "runs")
            if row["complete"] and receipt.get("policy") != NATIVE_POLICY:
                raise ValueError(f"Missing policy identity for {run.name}")
            if row["complete"]:
                tool_records = [json.loads(line) for line in (run / "native-tools.jsonl").read_text().splitlines()]
                requests = [x["response"] for x in tool_records]
                allowed = list(range(1, row["calls_with_usage"] + 1))
                if requests != allowed and not (row["state"] == "ProviderRefusal" and requests == allowed[:-1]):
                    raise ValueError(f"Tool trace does not align with native usage in {run.name}")
                if row["state"] == "Submitted" and not tool_records[-1].get("submitted"):
                    raise ValueError(f"Missing native submission receipt in {run.name}")
                if row["accepted"]:
                    checks = folder / "grade-verification" / run.name
                    proof = load(checks / "verification.json")
                    if (proof.get("candidate_sha256") != receipt["candidate_sha256"] or proof["id"] != row["id"]
                            or proof["model"] != model or proof["grade"] != "accepted" or proof.get("test_exit") != 0
                            or not (checks / "candidate.log").is_file()):
                        raise ValueError(f"Missing repeat grading evidence in {run.name}")
            rows.append(row)
    return rows


def native_sample(rows):
    by_task = {}
    for row in rows:
        by_task.setdefault(row["id"], []).append(row)
    tasks = sorted(task for task, group in by_task.items()
                   if len(group) == len(MODEL_LABELS) and all(r["complete"] for r in group))
    sample = [{**{name: row[name] for name in SAMPLE_FIELDS},
               "policy": NATIVE_POLICY if row["mode"] == "patch" else "shared-written"}
              for row in rows if row["id"] in tasks]
    categories = {}
    for category in CATEGORIES:
        group = [row for row in rows if row["category"] == category]
        paired = [row for row in group if row["id"] in tasks]
        categories[category] = {**stats(group), "paired": stats(paired),
                                "repo_bootstrap_95pct_total_median": repo_bootstrap(paired)}
    return {"method": "Draw complete joint tuples within category. Choose a task and a model uniformly, "
                      "or select the predeclared endpoint for each task. Keep policy fixed across the window. "
                      "Architecture and review share the original one-response data across policies.",
            "paired_task_ids": tasks, "categories": categories, "sample": sample}


def paired_csv(path, before, after):
    matched = {(r["id"], r["model"]): r for r in after}
    rows = []
    keys = ("returned_model", "complete", "accepted", "state", "outcome",
            "calls_with_usage", *FIELDS, "last_finish_reason", "reason")
    for old in before:
        new = matched[old["id"], old["model"]]
        pair = old["complete"] and new["complete"] and old["returned_model"] == new["returned_model"]
        record = {k: old[k] for k in ("id", "repo", "category", "source", "model")}
        record["paired_complete_same_endpoint"] = pair
        for label, row in (("fenced", old), ("native", new)):
            record.update({f"{label}_{k}": row[k] for k in keys})
            record[f"{label}_failure_group"] = failure_group(row)
        record.update({f"delta_{k}": new[k] - old[k] if pair else None for k in FIELDS})
        rows.append(record)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rerun", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("distribution", type=Path)
    args = parser.parse_args()
    original, assignments = collect(args.original)
    rerun = validate_rerun(args.original, args.rerun.resolve(), assignments)
    first = [r for r in original if r["mode"] == "patch"]
    written = [r for r in original if r["mode"] == "written"]
    full = summarize(args.original, original, assignments)
    by_model = {model: comparison([r for r in first if r["model"] == model],
                                  [r for r in rerun if r["model"] == model]) for model in MODEL_LABELS}
    full["tool_interface_comparison"] = {**comparison(first, rerun), "by_model": by_model,
                                          "policy_freeze": load(args.rerun / "freeze-native-tools.json")}
    full["monte_carlo_policies"] = {
        LEGACY_POLICY: {"paired_task_ids": full["paired_task_ids"], **full["monte_carlo"]},
        NATIVE_POLICY: native_sample(rerun + written),
    }
    baseline = {(r["id"], r["model"]): r for r in first if r["complete"]}
    matched_tasks = Counter(r["id"] for r in rerun if r["complete"]
                            and (r["id"], r["model"]) in baseline
                            and r["returned_model"] == baseline[r["id"], r["model"]]["returned_model"])
    common = sorted(task for task, n in matched_tasks.items() if n == len(MODEL_LABELS))
    full["monte_carlo_common_support"] = {
        "method": "Draw the same coding item and endpoint in both policies. "
                  "The support is restricted to items with complete records for all three endpoints in both rounds.",
        "paired_task_ids": common,
        "samples": {policy: [{name: row[name] for name in SAMPLE_FIELDS} for row in rows if row["id"] in common]
                    for policy, rows in ((LEGACY_POLICY, first), (NATIVE_POLICY, rerun))},
    }
    recorded = rerun.copy()
    for model in MODEL_LABELS:
        path = args.rerun / "smoke" / model / "native-usage.jsonl"
        receipts = usage(path, model)
        if len(receipts) < 2:
            raise ValueError(f"Missing native preflight receipt for {model}")
        recorded.append({"calls_with_usage": len(receipts),
                         **{key: sum(r[key] for r in receipts) for key in FIELDS[:2]}})
    for path in sorted((args.rerun / "development").glob("**/native-usage.jsonl")):
        model = path.parent.name.rsplit("---", 1)[-1].removeprefix("smoke-")
        receipts = usage(path, model)
        recorded.append({"calls_with_usage": len(receipts),
                         **{key: sum(r[key] for r in receipts) for key in FIELDS[:2]}})
    full["tool_interface_resource_ledger"] = {
        key: sum(r[key] for r in recorded) for key in ("calls_with_usage", *FIELDS[:2])}
    paired_csv(args.csv, first, rerun)
    args.distribution.write_text(json.dumps(full, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
