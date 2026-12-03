#!/usr/bin/env python3
"""Recover terminal benchmark receipts after a Docker cleanup interruption."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from breadth_panel import STAGE, digest
from commercial_plan import assignments
from repeat_panel import invoke
from validate_modern_screen import check_native_receipt, read_attempt

TERMINAL = {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"}


def restore_trajectory(work, model):
    trajectory = work / "trajectory.json"
    data = json.loads(trajectory.read_text())
    outcome = data["messages"][-1]["extra"]
    terminal = outcome["exit_status"]
    rows = [json.loads(line) for line in (work / "native-usage.jsonl").read_text().splitlines()]
    if (terminal not in TERMINAL or data["info"]["exit_status"] != terminal
            or not 0 < len(rows) == data["info"]["model_stats"]["api_calls"] <= 40):
        raise ValueError("A complete terminal agent trace is required")
    for i, row in enumerate(rows, 1):
        check_native_receipt(row, model, i, work.name)
    patch = work / "prediction.patch"
    submission = (outcome.get("submission") or "").strip()
    if terminal == "Submitted" and submission:
        accepted_text = outcome["submission"].rstrip("\n") + "\n"
        if patch.exists() and patch.read_text() != accepted_text:
            raise ValueError("The saved patch disagrees with the reported submission")
        if not patch.exists():
            with patch.open("x") as output:
                output.write(accepted_text)
    elif patch.exists():
        raise ValueError("A patch exists without a terminal submission")
    return {"harness_status": terminal, "calls": len(rows),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "generated_tokens": sum(r["generated_tokens"] for r in rows),
            "context_characters": 24_000, "patch_pending_independent_grading": patch.is_file()}


def recover(args, row, registry):
    model, suite, task = (row[k] for k in ("model", "benchmark", "issue"))
    function = suite == "HumanEvalFix"
    root = args.runs / ("function" if function else "repository")
    label = f"humaneval-{task.rsplit('/', 1)[1]}" if function else task
    output = root / f"{model}-{label}"
    log = output.with_suffix(output.suffix + ".log")
    if not log.is_file():
        return None
    error = log.read_text()
    if "in cleanup" not in error or "subprocess.CalledProcessError: Command '['docker', 'stop'," not in error:
        return None
    work = output / "attempt" if function else output
    summary = output / "summary.json"
    patch = work / "prediction.patch"
    grade = output / "grade"
    result = restore_trajectory(work, model)
    if function:
        if not (output / "baseline/passed").is_file():
            raise ValueError("The function fixture baseline is absent")
        if not summary.exists():
            if grade.exists():
                grade.rename(output / "grade-before-recovery")
            if invoke("function_repair.py", [args.function_data, task, model, "/dev/null", output, "--grade-existing"],
                      output / "recovery.log"):
                raise ValueError("Offline function regrading failed")
    else:
        if not summary.exists():
            outcome = {**registry[model, task], "execution_environment": "docker-linux-amd64", **result}
            with summary.open("x") as stream:
                json.dump(outcome, stream, indent=2)
        if patch.is_file() and not (grade / "summary.json").exists():
            if grade.exists():
                grade.rename(output / "grade-before-recovery")
            if invoke("grade_docker.py", [task, args.verified_data, grade, "--patch", patch], output / "recovery.log"):
                raise ValueError("Offline repository regrading failed")
    verified = read_attempt(root, model, task, suite, registered_stage=STAGE)
    return {**verified, "wave": 1}, digest(work / "trajectory.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("function_data", type=Path)
    parser.add_argument("verified_data", type=Path)
    args = parser.parse_args()
    current = args.runs / "assignments.json"
    initial = args.runs / "assignments-initial.json"
    if not initial.exists():
        with initial.open("x") as stream:
            stream.write(current.read_text())
    original = json.loads(initial.read_text())
    registry = {(r["model"], r["issue"]): r for r in assignments() if r["stage"] == STAGE}
    rows, repairs = [], []
    for row in original:
        replacement = None
        if not row.get("calls"):
            try:
                replacement = recover(args, row, registry)
            except (OSError, ValueError, KeyError, TypeError) as err:
                print(row["model"], row["issue"], str(err), flush=True)
        if replacement:
            result, trace_digest = replacement
            repairs.append({"model": row["model"], "issue": row["issue"], "benchmark": row["benchmark"],
                            "calls": result["calls"], "trajectory_sha256": trace_digest})
            row = result
        rows.append(row)
    (args.runs / "cleanup_recovery.json").write_text(json.dumps({"recovered": repairs,
            "recorded_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    current.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Recovered {len(repairs)} previously incomplete assignments from terminal trajectories")


if __name__ == "__main__":
    main()
