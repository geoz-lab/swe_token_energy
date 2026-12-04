#!/usr/bin/env python3
"""Validate and compare the six H100 file-tool attempts and external grades."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from analyze_attempts import assignments
from extract_task import DATASET_SHA256
from summarize import check_window

CHECKPOINTS = {
    "devstral": ("mistralai/Devstral-Small-2507", "bd165ab26cebbcc2eea2c4ecbfc07f3ac42b3c39"),
    "large": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"),
    "gpt-oss": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
}
ISSUES = ("pytest-dev__pytest-7521", "pytest-dev__pytest-7571")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_grade(grade, registered):
    for field in ("base_commit", "task_image"):
        if grade[field] != registered[field]:
            raise ValueError(f"Grading {field} disagrees with the manifest")
    if (grade["issue"], grade["dataset_sha256"], grade["grade_harness"]) != (
        registered["instance_id"], DATASET_SHA256, "4.1.0",
    ):
        raise ValueError("Grading used a different issue, dataset, or harness")


def verify_attempt(root, issue, checkpoint, registered, call_budget=16):
    [attempt] = read_jsonl(root / "attempt.jsonl")
    calls = read_jsonl(root / "calls.jsonl")
    if calls != attempt["calls"] or not 0 < len(calls) <= call_budget:
        raise ValueError(f"Incomplete or excessive calls in {root}")
    if (attempt.get("call_budget", 16), attempt.get("max_tokens", 1536), attempt.get("wall_limit_s", 360)) != (
        call_budget, 1536, 360,
    ):
        raise ValueError(f"Attempt did not use the registered budget in {root}")
    if (attempt["model"], attempt["model_revision"]) != checkpoint or attempt["attempt_id"] != registered["attempt_id"]:
        raise ValueError(f"Unexpected model or issue in {root}")
    if attempt["gpu"] != "NVIDIA H100 80GB HBM3" or attempt["adapter_exit_code"] != 0:
        raise ValueError(f"GPU or adapter execution failed in {root}")
    policy = attempt["policy_window"]
    check_window(policy)
    if attempt["gpu_policy_j"] != policy["gpu_j"]:
        raise ValueError(f"Attempt energy disagrees with the policy window in {root}")
    if len({row["cache_salt"] for row in calls}) != 1 or calls[0]["cached_tokens"] != 0:
        raise ValueError(f"Attempt did not start from a fresh cache in {root}")

    previous = policy["start"]["monotonic_ns"]
    prompt = completion = request_j = 0
    for row in calls:
        previous = check_window(row, previous, allow_zero=True)
        request_j += row["gpu_j"]
        context_stop = attempt.get("stop_reason") == "context_limit" or attempt["adapter_status"] == "budget_stop"
        if row["status"] == 400 and row is calls[-1] and context_stop:
            continue
        usage = row["native_usage"]
        tokens = row["prompt_tokens"], row["completion_tokens"]
        if (row["status"] != 200 or tokens != (usage["prompt_tokens"], usage["completion_tokens"])
                or not all(type(token) is int for token in tokens)
                or not (tokens[0] > 0 and 0 <= tokens[1] <= 1536) or sum(tokens) != usage["total_tokens"]):
            raise ValueError(f"Invalid native usage in {root}")
        prompt += tokens[0]
        completion += tokens[1]
    if previous > policy["end"]["monotonic_ns"] or request_j > policy["gpu_j"] + 0.001:
        raise ValueError(f"Requests extend beyond the measured attempt in {root}")

    status = attempt["adapter_status"]
    outcome = status
    grade = None
    if status == "submitted":
        patch = (root / "adapter/prediction.patch").read_bytes()
        grade = json.loads((root / "grade/summary.json").read_text())
        verify_grade(grade, registered)
        if grade["candidate_sha256"] != sha256(patch).hexdigest() or attempt["patch_sha256"] != grade["candidate_sha256"]:
            raise ValueError(f"Grade is for a different patch in {root}")
        outcome = grade["status"]
        if outcome not in {"accepted", "rejected", "unappliable_patch", "changes_grading_assets"}:
            raise ValueError(f"Grade did not establish an acceptance outcome in {root}: {outcome}")
    elif status not in {"empty_patch", "agent_timeout", "budget_stop"}:
        raise ValueError(f"Infrastructure error in {root}")
    actions = read_jsonl(root / "adapter/actions.jsonl")
    if len(actions) > len(calls):
        raise ValueError(f"More tool responses than calls in {root}")
    result = {
        "issue": issue, "model": attempt["model"], "revision": attempt["model_revision"],
        "job_id": attempt["job_id"], "seed": registered["seed"], "outcome": outcome,
        "calls": len(calls), "responses_with_usage": sum(row["status"] == 200 for row in calls),
        "invalid_actions": sum(row["result"].startswith("Invalid action:") for row in actions),
        "source_edits": sum(row["result"].startswith("Updated ") for row in actions),
        "requests_with_zero_counter_delta": sum(row["gpu_j"] == 0 for row in calls),
        "input_tokens": prompt, "generated_tokens": completion,
        "gpu_policy_wh": policy["gpu_j"] / 3600, "attempt_seconds": policy["seconds"],
        "patch_sha256": attempt["patch_sha256"], "grade": grade,
        "attempt_sha256": sha256((root / "attempt.jsonl").read_bytes()).hexdigest(),
    }
    if call_budget != 16:
        result["stop_reason"] = attempt["stop_reason"]
    return result, (attempt["job_id"], attempt["gpu_uuid"], calls[0]["cache_salt"])


def compare(root, job_id, call_budget=16):
    registered = {row["instance_id"]: row for row in assignments() if row["seed"] == 101}
    for issue in ISSUES:
        grade = json.loads((root / f"baseline-{issue}" / "summary.json").read_text())
        verify_grade(grade, registered[issue])
        if not grade["passed"]:
            raise ValueError(f"Clean or reference grading failed for {issue}")
    runs, provenance, rows = [], [], []
    images = {(root / profile / "vllm-image.txt").read_text().strip() for profile in CHECKPOINTS}
    if len(images) != 1 or not next(iter(images)).endswith("/vllm-v0.23.0.sif"):
        raise ValueError("Expected the same pinned serving image for all models")
    for profile, checkpoint in CHECKPOINTS.items():
        if (root / profile / "vllm-version.txt").read_text().strip() != "0.23.0":
            raise ValueError(f"Unexpected vLLM version for {profile}")
        if call_budget != 16:
            expected = [{"action": "read", "path": "example.py", "start": 1, "end": 5}, {"action": "submit"}]
            if read_jsonl(root / profile / "tool-preflight.jsonl") != [{"expected": x, "actual": x} for x in expected]:
                raise ValueError(f"Live tool validation failed for {profile}")
        block = []
        for issue in ISSUES:
            run, identity = verify_attempt(root / profile / issue, issue, checkpoint, registered[issue], call_budget)
            block.append(run)
            provenance.append(identity)
        runs.extend(block)
        accepted = sum(run["outcome"] == "accepted" for run in block)
        energy = sum(run["gpu_policy_wh"] for run in block)
        rows.append({"model": checkpoint[0], "attempts": len(block), "accepted": accepted,
                     "input_tokens": sum(run["input_tokens"] for run in block),
                     "generated_tokens": sum(run["generated_tokens"] for run in block),
                     "total_gpu_policy_wh": energy, "gpu_wh_per_accepted_task": energy / accepted if accepted else None})
    if {job for job, _, _ in provenance} != {job_id} or len({gpu for _, gpu, _ in provenance}) != 1:
        raise ValueError("Expected the same registered H100 allocation for all six attempts")
    if len({salt for _, _, salt in provenance}) != len(runs):
        raise ValueError("Attempts reused a cache salt")
    result = {"job_id": job_id, "boundary": "H100 GPU policy windows", "attempts": runs, "by_model": rows}
    if call_budget != 16:
        result["call_budget_per_attempt"] = call_budget
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--call-budget", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.job_id, args.call_budget), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
