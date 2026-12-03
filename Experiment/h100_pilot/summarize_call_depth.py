#!/usr/bin/env python3
"""Revalidate repeated Table 1 runs and report verified exposure by endpoint."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from repeat_panel import NEW_TARGET, SUITES, TARGETS
from validate_modern_screen import LABELS, check_native_receipt, read_attempt


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def depth_rows(root, historical):
    plan = load(root / "plan.json")
    if plan["historical_attempts_sha256"] != digest(historical):
        raise ValueError("The historical Table 1 source changed after registration")
    for task, expected in plan["visible_task_sha256"].items():
        if digest(root / "tasks" / f"{task}.json") != expected:
            raise ValueError(f"Different issue prompt for {task}")
    statuses = load(root / "status.json")
    if len(statuses) != len(LABELS) or {item["model"] for item in statuses} != set(LABELS):
        raise ValueError("One or more endpoint arms did not finish")
    seen_receipts = set()
    for model in LABELS:
        for folder in sorted((root / model).glob("*-*")):
            name, repeat = folder.name.rsplit("-", 1)
            suite = "HumanEvalFix" if name == "simple" else "SWE-bench Verified"
            expected = load(folder / "wave.json")
            if [r["issue"] for r in expected] != list(SUITES[suite]):
                raise ValueError(f"Unbalanced task wave in {folder}")
            for row in expected:
                if row["model"] != model or row["benchmark"] != suite or row["wave"] != int(repeat):
                    raise ValueError(f"Wave metadata mismatch in {folder}")
                if "calls" in row:
                    validated = read_attempt(folder, model, row["issue"], suite, int(repeat),
                                             registered_stage="modern_depth")
                    if row != {**validated, "wave": int(repeat)}:
                        raise ValueError(f"Wave receipt mismatch in {folder}")
                    receipt_hash = validated["native_usage_sha256"]
                    if receipt_hash in seen_receipts:
                        raise ValueError(f"Duplicate request trace in {folder}")
                    seen_receipts.add(receipt_hash)
                yield {**row, "cohort": "expanded-depth", "repeat": int(repeat)}


def integerize(row):
    for key in ("calls", "input_tokens", "generated_tokens", "repeat"):
        if row.get(key):
            row[key] = int(row[key])
    return row


def metrics(records):
    complete = [r for r in records if r.get("calls")]
    return {
        "assigned": len(records), "complete": len(complete), "verified_calls": sum(r["calls"] for r in complete),
        "accepted": sum(r["grade"] == "accepted" for r in complete),
        "median_calls_per_attempt": median(r["calls"] for r in complete) if complete else None,
        "median_input_per_call": median(r["input_tokens"] / r["calls"] for r in complete) if complete else None,
        "median_tokens_per_attempt": median(r["input_tokens"] + r["generated_tokens"] for r in complete)
        if complete else None,
        "terminal_states": dict(Counter(r["policy_status"] if r.get("calls") else "incomplete" for r in records)),
        "returned_versions": dict(Counter(r["returned_model"] for r in complete)),
    }


def usage_resource(root):
    fields = ("input_tokens", "generated_tokens")
    result = {"responses": 0, **dict.fromkeys(fields, 0)}
    by_endpoint = {}
    for file in sorted(root.glob("*/*/*/**/native-usage.jsonl")):
        model, wave, *_ = file.relative_to(root).parts
        suite = "HumanEvalFix" if wave.startswith("simple-") else "SWE-bench Verified"
        counts = by_endpoint.setdefault(model, {}).setdefault(suite, Counter())
        for index, line in enumerate(file.read_text().splitlines(), 1):
            receipt = json.loads(line)
            result["responses"] += 1
            counts["responses"] += 1
            try:
                check_native_receipt(receipt, model, index, file.parent.name)
            except (KeyError, TypeError, ValueError):
                counts["unverified_responses"] += 1
            for field in fields:
                result[field] += receipt[field]
                counts[field] += receipt[field]
    return result, by_endpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("json", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    with args.historical.open(newline="") as handle:
        prior = [integerize(r) for r in csv.DictReader(handle)]
    new = list(depth_rows(args.root, args.historical))
    records = prior + new
    resource, logged_usage = usage_resource(args.root)
    summary, lines = {}, []
    for model, label in LABELS.items():
        fields, model_results = [label], {}
        for suite in ("SWE-bench Verified", "HumanEvalFix"):
            selected = [r for r in records if r["model"] == model and r["benchmark"] == suite]
            overall = metrics(selected)
            extra = metrics([r for r in selected if r["cohort"] == "expanded-depth"])
            receipts = logged_usage.get(model, {}).get(suite, {})
            extra["all_logged_responses"] = receipts.get("responses", 0)
            extra["verified_responses_in_incomplete_attempts"] = (
                extra["all_logged_responses"] - receipts.get("unverified_responses", 0) - extra["verified_calls"]
            )
            if extra["verified_responses_in_incomplete_attempts"] < 0:
                raise ValueError(f"More verified calls than verified response receipts for {model}")
            overall["new"] = extra
            overall["fixed_matched_wave"] = metrics([r for r in selected if r.get("wave") == 3])
            model_results[suite] = overall
            calls = f"{overall['verified_calls']} ({extra['verified_calls']})"
            fields += [calls, f"{overall['median_calls_per_attempt']:g}",
                       f"{overall['median_input_per_call'] / 1000:.2f}",
                       f"{overall['median_tokens_per_attempt'] / 1000:.1f}",
                       f"{overall['accepted']}/{overall['complete']}"]
        additional = sum(m["new"]["verified_calls"] for m in model_results.values())
        met = additional >= NEW_TARGET and all(model_results[s]["verified_calls"] >= TARGETS[s] for s in SUITES)
        summary[model] = {"suites": model_results, "new_verified_calls": additional, "targets_met": met}
        lines.append(" & ".join(fields) + r" \\")
    args.table.write_text("\\newcommand{\\TableOneDepthRows}{%\n" + "\n".join(lines) + "\n}\n")
    fields = ["model", "benchmark", "issue", "cohort", "repeat", "returned_model", "policy_status", "grade",
              "calls", "input_tokens", "generated_tokens", "total_tokens", "reason"]
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in records:
            if row.get("calls"):
                row["total_tokens"] = row["input_tokens"] + row["generated_tokens"]
            writer.writerow(row)
    result = {"models": summary, "new": metrics(new), "combined": metrics(records),
              "resource_ledger": resource, "targets_expanded": TARGETS, "new_target": NEW_TARGET}
    args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
