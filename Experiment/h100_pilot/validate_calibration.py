#!/usr/bin/env python3
"""Reconcile eight local patch grades with independent H100 meter records."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from calibration_client import MODEL, REVISION
from calibration_meter import CALL_LIMIT, SEED, cohort
from extract_task import DATASET_SHA256
from summarize import check_window


def validate(meter, local, baselines, job_id):
    attempts = []
    previous = 0
    devices = set()
    for issue, task in cohort().items():
        baseline = json.loads((baselines / f"baseline-{issue}" / "summary.json").read_text())
        base, reference = (baseline["checks"][phase] for phase in ("base", "reference"))
        # Two pylint baselines fail in distinct ways on the registered base.
        # Candidate acceptance still requires every official repair and regression.
        expected_base_failure = (
            baseline["passed"]
            or (issue == "pylint-dev__pylint-8898" and base["fail_to_pass_failed"] > 0
                and base["pass_to_pass_passed"] == base["pass_to_pass_required"] - 1)
            or (issue == "pylint-dev__pylint-4604" and base["all_markers_present"]
                and base["status"] == "incomplete_grading"
                and "cannot import name 'IS_PYPY'" in
                (baselines / f"baseline-{issue}" / "base" / "output.log").read_text())
        )
        if not (expected_base_failure and reference["status"] == "accepted"
                and baseline["issue"] == issue
                and baseline["dataset_sha256"] == DATASET_SHA256
                and baseline["base_commit"] == task["base_commit"]
                and baseline["task_image"] == task["task_image"]):
            raise ValueError(f"Clean and reference grading failed for {issue}")
        source = meter / issue
        row = json.loads((source / "attempt.jsonl").read_text())
        if row != json.loads((local / issue / "attempt.json").read_text()):
            raise ValueError(f"Client and meter audits disagree for {issue}")
        devices.add(row["gpu_uuid"])
        if (row["attempt_id"] != f"{issue}:{SEED}" or row["job_id"] != job_id
                or (row["model"], row["model_revision"]) != (MODEL, REVISION) or "H100" not in row["gpu"]):
            raise ValueError(f"Unexpected configuration for {issue}")
        policy = row["policy_window"]
        previous = check_window(policy, previous)
        calls = [json.loads(line) for line in (source / "calls.jsonl").read_text().splitlines()]
        if not 0 < len(calls) <= CALL_LIMIT or calls != row["calls"]:
            raise ValueError(f"Incomplete request trace for {issue}")
        call_end = policy["start"]["monotonic_ns"]
        for index, call in enumerate(calls, 1):
            call_end = check_window(call, call_end, allow_zero=True)
            native = call["native_usage"]
            prompt, output, cached = (call.get(key) for key in
                                      ("prompt_tokens", "completion_tokens", "cached_tokens"))
            if (call["request"] != index or call["status"] != 200
                    or any(type(value) is not int for value in (prompt, output, cached))
                    or not 0 <= cached <= prompt or not 0 <= output or prompt <= 0
                    or (native["prompt_tokens"], native["completion_tokens"], native["total_tokens"])
                    != (prompt, output, prompt + output)):
                raise ValueError(f"Incomplete native usage for {issue}, request {index}")
        request_j = sum(call["gpu_j"] for call in calls)
        if (call_end > previous or not math.isclose(request_j, row["gpu_request_j"])
                or not math.isclose(row["gpu_policy_j"], policy["gpu_j"])
                or request_j > policy["gpu_j"]):
            raise ValueError(f"Request and policy energy boundaries disagree for {issue}")
        patch = local / issue / "prediction.patch"
        grade = "no_patch"
        if patch.is_file():
            checked = json.loads((patch.parent / "grade" / "summary.json").read_text())
            if (checked["candidate_sha256"] != row["patch_sha256"]
                    or row["patch_sha256"] != sha256(patch.read_bytes()).hexdigest()
                    or any(checked[key] != baseline[key] for key in
                           ("dataset_sha256", "issue", "base_commit", "task_image"))):
                raise ValueError(f"Independent grading disagrees for {issue}")
            grade = checked["status"]
            if grade == "incomplete_grading":
                output = (patch.parent / "grade" / "candidate" / "output.log").read_text()
                if (issue != "pylint-dev__pylint-4604" or not checked["all_markers_present"]
                        or "cannot import name 'IS_PYPY'" not in output):
                    raise ValueError(f"Unresolved independent grade for {issue}")
                grade = "failed_test_collection"
        elif row["patch_sha256"] is not None:
            raise ValueError(f"Submitted patch is missing for {issue}")
        if not row["adapter_status"] or row["adapter_status"] in {"RuntimeError", "infrastructure_error"}:
            raise ValueError(f"Policy did not complete for {issue}")
        attempts.append({"issue": issue, "calls": len(calls), "grade": grade,
                         "policy_status": row["adapter_status"], "gpu_request_j": request_j,
                         "gpu_policy_j": policy["gpu_j"], "seconds": policy["seconds"],
                         "native_trace_sha256": sha256((source / "calls.jsonl").read_bytes()).hexdigest(),
                         "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
                         "cached_tokens": sum(call["cached_tokens"] for call in calls),
                         "completion_tokens": sum(call["completion_tokens"] for call in calls)})
    if len(devices) != 1:
        raise ValueError("Calibration did not run on a single GPU")
    accepted = sum(row["grade"] == "accepted" for row in attempts)
    total_j = sum(row["gpu_policy_j"] for row in attempts)
    return {"model": MODEL, "revision": REVISION, "job_id": job_id, "accepted": accepted,
            "complete_attempts": len(attempts), "gpu_policy_total_kwh": total_j / 3_600_000,
            "gpu_wh_per_accepted_task": total_j / 3600 / accepted if accepted else None,
            "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meter", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.meter, args.local, args.baselines, args.job_id), indent=2))
