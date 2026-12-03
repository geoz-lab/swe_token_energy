#!/usr/bin/env python3
"""Reconcile the balanced breadth panel and render its Table 1 rows."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from breadth_panel import MODELS, STAGE, SUITES, TASKS, digest
from validate_modern_screen import LABELS, check_native_receipt, read_attempt

DIRECTORY = {"SWE-bench Verified": "repository", "HumanEvalFix": "function"}


def collect(root):
    plan = json.loads((root / "plan.json").read_text())
    expected = {(model, suite, issue) for model in MODELS for suite, cases in SUITES.items() for issue in cases}
    if plan["models"] != list(MODELS) or plan["suites"] != {suite: list(cases) for suite, cases in SUITES.items()}:
        raise ValueError("The plan and registered test panel disagree")
    if plan["task_registry_sha256"] != digest(TASKS):
        raise ValueError("The frozen repository image registry changed")
    for name, sha in plan["prompts"].items():
        if digest(root / "tasks" / name) != sha:
            raise ValueError(f"Visible fixture changed: {name}")
    rows = json.loads((root / "assignments.json").read_text())
    index = {(r["model"], r["benchmark"], r["issue"]): r for r in rows}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError("Each registered endpoint and task pair must have exactly one record")
    hashes = set()
    for key, row in index.items():
        if not row.get("calls"):
            if "reason" not in row:
                raise ValueError(f"Missing failure reason for {key}")
            continue
        model, suite, issue = key
        actual = read_attempt(root / DIRECTORY[suite], model, issue, suite, registered_stage=STAGE)
        if row != {**actual, "wave": 1} or actual["native_usage_sha256"] in hashes:
            raise ValueError(f"Receipt mismatch or duplication for {key}")
        hashes.add(actual["native_usage_sha256"])
    return index


def describe(rows):
    complete = [r for r in rows if r.get("calls")]
    return {
        "assigned": len(rows), "complete": len(complete),
        "accepted": sum(r["grade"] == "accepted" for r in complete),
        "calls": sum(r["calls"] for r in complete),
        "median_input": median(r["input_tokens"] for r in complete) if complete else None,
        "median_generated": median(r["generated_tokens"] for r in complete) if complete else None,
        "versions": dict(Counter(r["returned_model"] for r in complete)),
        "outcomes": dict(Counter(r.get("grade", "incomplete") for r in rows)),
    }


def resource(root):
    totals = Counter()
    for folder in DIRECTORY.values():
        for log in (root / folder).glob("*/**/native-usage.jsonl"):
            for index, line in enumerate(log.read_text().splitlines(), 1):
                row = json.loads(line)
                try:
                    check_native_receipt(row, row["requested_model"], index, str(log))
                except (KeyError, TypeError, ValueError):
                    totals["unverified_responses"] += 1
                totals.update(responses=1, input_tokens=row["input_tokens"], generated_tokens=row["generated_tokens"])
    return dict(totals)


def render(index):
    lines = [r"\newcommand{\BreadthRows}{%"]
    counts = {}
    supports = {suite: [case for case in cases if all(index[model, suite, case].get("calls")
                                                       for model in MODELS)]
                for suite, cases in SUITES.items()}
    for model, label in LABELS.items():
        fields = [label]
        counts[model] = {}
        for suite, cases in SUITES.items():
            stats = describe([index[model, suite, case] for case in cases])
            counts[model][suite] = stats
            n = stats["complete"]
            fields += [f"{n}/{len(cases)}", str(stats["calls"]),
                       f"{stats['median_input']/1e3:.1f}" if n else "--",
                       f"{stats['median_generated']/1e3:.2f}" if n else "--",
                       f"{stats['accepted']}/{n}"]
        lines.append(" & ".join(fields) + r" \\")
    return counts, supports, "\n".join([*lines, "}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    index = collect(args.runs)
    counts, common, latex = render(index)
    recovery = args.runs / "cleanup_recovery.json"
    recovered = json.loads(recovery.read_text())["recovered"] if recovery.exists() else []
    if recovered:
        initial = {(r["model"], r["benchmark"], r["issue"]): r
                   for r in json.loads((args.runs / "assignments-initial.json").read_text())}
        for row in recovered:
            key = (row["model"], row["benchmark"], row["issue"])
            model, suite, issue = key
            function = suite == "HumanEvalFix"
            label = f"humaneval-{issue.rsplit('/', 1)[1]}" if function else issue
            attempt = args.runs / DIRECTORY[suite] / f"{model}-{label}"
            trace = (attempt / "attempt" if function else attempt) / "trajectory.json"
            if initial[key].get("calls") or index[key]["calls"] != row["calls"] or digest(trace) != row["trajectory_sha256"]:
                raise ValueError(f"Recovery provenance disagrees for {key}")
    observed = {suite: [case for case in cases if any(index[model, suite, case].get("calls") for model in MODELS)]
                for suite, cases in SUITES.items()}
    retry = args.runs / "function_preflight_retry.json"
    retries = json.loads(retry.read_text()) if retry.exists() else {"attempts": []}
    report = {"overall": describe(list(index.values())), "models": counts,
              "complete_cases_on_all_endpoints": common, "resource_ledger": resource(args.runs),
              "observed_cases": observed, "recovered_cleanup_attempts": len(recovered),
              "fixture_preflight_retries": len(retries["attempts"])}
    args.summary.write_text(json.dumps(report, indent=2) + "\n")
    args.table.write_text(latex)
    columns = ("model", "benchmark", "issue", "returned_model", "grade", "policy_status", "calls",
               "input_tokens", "generated_tokens", "total_tokens", "reason", "native_usage_sha256")
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in index.values():
            total = row["input_tokens"] + row["generated_tokens"] if row.get("calls") else None
            writer.writerow({**row, "total_tokens": total})


if __name__ == "__main__":
    main()
