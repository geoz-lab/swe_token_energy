#!/usr/bin/env python3
"""Revalidate native receipts and summarize paired, date-screened work items."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import median

CUTOFF = "2026-11-19T00:00:00Z"
CATEGORIES = ("New features", "Debugging", "Architecture and design", "Pull request review")
FIELDS = ("input_tokens", "generated_tokens", "total_tokens")
MODEL_LABELS = {"gpt-6.2-sol": "GPT-6.2 Sol", "claude-fable-5-2": "Claude Fable 5.2",
                "gemini-4-neon": "Gemini 4 Neon"}
RELEASE_DATES = {"gpt-6.2-sol": "2026-11-17", "claude-fable-5-2": "2026-11-09",
                 "gemini-4-neon": "2026-11-18"}
OK_STATES = {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError", "ProviderRefusal"}
CAPPED = {"max_tokens", "MAX_TOKENS"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def usage(path, model):
    receipts = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for number, receipt in enumerate(receipts, 1):
        native = receipt["native_usage"]
        if model.startswith("gemini-"):
            inputs = native["promptTokenCount"]
            generated = native["totalTokenCount"] - inputs
            thinking = native.get("thoughtsTokenCount")
        elif model.startswith("claude-"):
            inputs = native["input_tokens"] + (native.get("cache_read_input_tokens") or 0)
            inputs += native.get("cache_creation_input_tokens") or 0
            generated = native["output_tokens"]
            thinking = (native.get("output_tokens_details") or {}).get("thinking_tokens")
        else:
            inputs, generated = native["input_tokens"], native["output_tokens"]
            if inputs + generated != native["total_tokens"]:
                raise ValueError(f"Total usage mismatch in {path}, call {number}")
            thinking = (native.get("output_tokens_details") or {}).get("reasoning_tokens")
        if (receipt["request"], receipt["requested_model"], receipt["input_tokens"],
            receipt["generated_tokens"], receipt["thinking_tokens"]) != (number, model, inputs, generated, thinking):
            raise ValueError(f"Native usage mismatch in {path}, call {number}")
    return receipts


def attempt(root, case, model, ratings, *, run_directory="runs"):
    task = case["id"]
    folder = root / run_directory / f"{task}---{model}"
    summary = load(folder / "summary.json")
    if (task, model, case["category"], case["mode"]) != (
            summary["id"], summary["model"], summary["category"], summary["mode"]):
        raise ValueError(f"Assignment metadata mismatch in {folder}")
    receipts = usage(folder / "native-usage.jsonl", model)
    versions = sorted({r["returned_model"] for r in receipts if r["returned_model"]})
    state = summary.get("state") or summary.get("harness_status") or ""
    outcome, reason = summary["grade"], summary.get("reason", "")
    totals = {field: sum(r[field] for r in receipts) for field in FIELDS[:2]}
    complete = (bool(receipts) and len(versions) == 1
                and (versions[0] == model or versions[0].startswith(model + "-"))
                and len(receipts) == summary.get("calls")
                and all(totals[k] == summary.get(k) for k in totals)
                and outcome not in {"incomplete", "grader_patch_did_not_apply"})
    if case["mode"] == "patch":
        complete = complete and state in OK_STATES
        if "candidate_sha256" in summary and digest(folder / "prediction.patch") != summary["candidate_sha256"]:
            raise ValueError(f"Submission hash mismatch in {folder}")
        if outcome == "accepted" and (summary.get("test_exit") != 0 or not (folder / "grade/candidate.log").is_file()):
            raise ValueError(f"Missing passing test record in {folder}")
        reason = reason or summary.get("outcome_detail", "")
        if outcome == "test_failure" and summary.get("policy"):
            log = (folder / "grade/candidate.log").read_text().splitlines()
            failed_checks = [line.strip() for line in log
                             if line.startswith(("FAILED ", "ERROR ")) or ": error:" in line]
            reason = " | ".join(failed_checks[:3])[:400] or f"Candidate checks exited {summary.get('test_exit')}"
            if summary.get("test_exit") == -1:
                complete, outcome, reason = False, "grader_execution_failure", "Candidate check did not return a usable exit status"
        if outcome == "scope_violation" and summary.get("policy"):
            outside = sorted(set(summary["paths"]) - set(case["allowed_paths"]))
            reason = "Paths outside the grading scope: " + ", ".join(outside)
        if outcome == "no_submission" and (state == "ProviderRefusal"
                                            or receipts and receipts[-1]["finish_reason"] == "refusal"):
            outcome, reason = "provider_refusal", "Endpoint returned a refusal on its final call"
        elif outcome == "no_submission" and state == "RepeatedFormatError" and not summary.get("policy"):
            errors = load(folder / "format-errors.json")
            reason = ("Repeated command-format errors. "
                      f"Zero actions in {errors['zero_actions']} responses. "
                      f"Multiple actions in {errors['multiple_actions']} responses.")
        elif outcome == "no_submission" and state == "LimitsExceeded" and len(receipts) == 25:
            reason = "Reached the 25-call limit"
    elif outcome == "pending_rubric":
        rating = ratings[task, model]
        rubric = load(root / "cases" / task / "rubric.json")
        if (len(rating["criterion_passes"]) != len(rubric["criteria"])
                or not all(type(passed) is bool for passed in rating["criterion_passes"])
                or rating["submission_sha256"] != digest(folder / "submission.txt")):
            raise ValueError(f"Rubric receipt mismatch in {folder}")
        outcome = "accepted" if all(rating["criterion_passes"]) else "rubric_failure"
        reason = rating["reason"] if outcome != "accepted" else ""
    if not complete and not reason:
        reason = state or outcome or "Incomplete token or grading record"
    if outcome != "accepted" and not reason:
        reason = {"no_submission": state or "No deliverable",
                  "empty_response": "No visible response (" + state + ")",
                  "test_failure": f"Candidate tests exited {summary.get('test_exit')}"}.get(outcome, outcome)
    return {"id": task, "category": case["category"], "mode": case["mode"], "repo": case["repo"],
            "source": case["source"], "earliest_recorded_artifact": case["earliest_recorded_artifact"],
            "model": model, "returned_model": "|".join(versions), "state": state, "outcome": outcome,
            "accepted": outcome == "accepted" if complete else None, "complete": complete,
            "calls_with_usage": len(receipts), **totals, "total_tokens": sum(totals.values()),
            "output_cap_finish": any(r["finish_reason"] in CAPPED or
                                     (r["finish_reason"] == "incomplete"
                                      and r["generated_tokens"] >= r.get("output_budget", 8192))
                                     for r in receipts), "reason": reason,
            "last_finish_reason": receipts[-1]["finish_reason"] if receipts else "",
            "usage_sha256": digest(folder / "native-usage.jsonl") if receipts else "",
            "thinking_tokens": sum(r["thinking_tokens"] for r in receipts)
            if receipts and all(r["thinking_tokens"] is not None for r in receipts) else None}


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    result = []
    for q in (.1, .5, .9):
        p = q * (len(values) - 1)
        a, b = math.floor(p), math.ceil(p)
        result.append(round(values[a] + (p - a) * (values[b] - values[a]), 1))
    return result


def repo_bootstrap(rows):
    repos = sorted({r["repo"] for r in rows})
    if len(repos) < 2:
        return None
    groups = {repo: [r["total_tokens"] for r in rows if r["repo"] == repo] for repo in repos}
    generator = random.Random(20261202)
    medians = sorted(median(token for repo in generator.choices(repos, k=len(repos)) for token in groups[repo])
                     for _ in range(4000))
    return [medians[99], medians[3899]]


def stats(rows):
    complete = [r for r in rows if r["complete"]]
    return {"tasks": len({r["id"] for r in rows}), "repos": len({r["repo"] for r in rows}),
            "assigned": len(rows), "complete": len(complete),
            "accepted": sum(r["accepted"] for r in complete),
            "output_cap_finishes": sum(r["output_cap_finish"] for r in complete),
            "outcomes": dict(Counter(r["outcome"] if r["complete"] else "incomplete" for r in rows)),
            "p10_p50_p90": {field: quantiles(r[field] for r in complete) for field in FIELDS}}


def collect(root):
    rows, assignments = [], {}
    ratings = {(r["id"], r["model"]): r for r in load(root / "written-grades.json")}
    freezes = [load(root / f"freeze-{mode}.json") for mode in ("patch", "written", "written-expansion")]
    if (root / "freeze-patch-expansion.json").is_file():
        freezes.append(load(root / "freeze-patch-expansion.json"))
    for freeze in freezes:
        if tuple(freeze["models"]) != tuple(MODEL_LABELS):
            raise ValueError("Frozen model panel mismatch")
        for task, hashes in freeze["cases"].items():
            if task in assignments:
                raise ValueError(f"Duplicate frozen assignment for {task}")
            folder = root / "cases" / task
            for filename, expected in hashes.items():
                # The large checkout tarball is separately retrievable by the pinned commit.
                if filename != "base.tar.gz" and digest(folder / filename) != expected:
                    raise ValueError(f"Frozen file mismatch in {folder}")
            case = load(folder / "case.json")
            if case["category"] not in CATEGORIES or case["earliest_recorded_artifact"] <= CUTOFF:
                raise ValueError(f"Task does not meet the date/category rule in {folder}")
            if case["mode"] == "patch":
                gate = load(root / "baselines" / task / "summary.json")
                if (gate["id"] != task or not gate["passed"] or gate["reference_exit"] != 0
                        or gate["base_tar_sha256"] != hashes["base.tar.gz"]
                        or gate["test_patch_sha256"] != hashes["tests.patch"]):
                    raise ValueError(f"Offline gate mismatch in {folder}")
            assignments[task] = case
            rows.extend(attempt(root, case, model, ratings) for model in MODEL_LABELS)
    return rows, assignments


def summarize(root, rows, assignments):
    pairs = sorted(task for task in assignments
                   if all(r["complete"] for r in rows if r["id"] == task))
    sensitivity = root / "feasibility-4096"
    recorded = [r for r in rows]
    for folder in sorted(sensitivity.glob("*---*")):
        if folder.is_dir():
            model = folder.name.rsplit("---", 1)[1]
            receipts = usage(folder / "native-usage.jsonl", model)
            recorded.append({"calls_with_usage": len(receipts),
                             **{key: sum(r[key] for r in receipts) for key in FIELDS[:2]}})
    for probe in load(root / "preflight.json"):
        recorded.append({"calls_with_usage": 1, **probe["counts"]})
    by_category = {}
    for category in CATEGORIES:
        group = [r for r in rows if r["category"] == category]
        paired = [r for r in group if r["id"] in pairs]
        by_category[category] = {**stats(group), "paired": stats(paired),
                                 "repo_bootstrap_95pct_total_median": repo_bootstrap(paired),
                                 "by_model": {model: stats([r for r in group if r["model"] == model])
                                              for model in MODEL_LABELS}}
    return {"public_artifact_cutoff_utc": CUTOFF, "models": MODEL_LABELS, "model_release_dates": RELEASE_DATES,
            "distinct_source_pulls": len({c["source"] for c in assignments.values()}),
            "summary": stats(rows), "by_model": {model: stats([r for r in rows if r["model"] == model])
                                                 for model in MODEL_LABELS},
            "by_category": by_category, "paired_task_ids": pairs,
            "monte_carlo": {
                "method": "Within a category, draw a paired task uniformly and one of its three model rows uniformly. "
                          "For a fixed endpoint, select that endpoint's row. Draw the input, output and outcome jointly. "
                          "Treat observed caps as policy outcomes and keep model selection fixed per scenario if appropriate.",
                "sample": [{key: r[key] for key in ("id", "category", "repo", "model", *FIELDS, "accepted",
                                                    "outcome", "output_cap_finish")} for r in rows if r["id"] in pairs]},
            "resource_ledger": {key: sum(r[key] for r in recorded) for key in ("calls_with_usage", *FIELDS[:2])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("json_path", type=Path)
    args = parser.parse_args()
    rows, assignments = collect(args.receipts)
    result = summarize(args.receipts, rows, assignments)
    with args.csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    args.json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
