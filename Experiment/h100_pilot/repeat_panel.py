#!/usr/bin/env python3
"""Add balanced four-task waves until Table 1's verified generation-call targets are met."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from commercial_plan import ADDITIONAL_MODERN_ISSUES, DEPTH_REPEATS, MODERN_ISSUES, MODERN_MODELS
from function_repair import ADDITIONAL_ISSUES, ISSUES
from validate_modern_screen import read_attempt

SUITES = {"HumanEvalFix": ISSUES + ADDITIONAL_ISSUES,
          "SWE-bench Verified": MODERN_ISSUES + ADDITIONAL_MODERN_ISSUES}
TARGETS = {"HumanEvalFix": 101, "SWE-bench Verified": 31}
NEW_TARGET = 50
CODE = Path(__file__).resolve().parent


def historical_counts(path):
    counts = Counter()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["calls"]:
                counts[row["model"], row["benchmark"]] += int(row["calls"])
    return counts


def invoke(script, args, log):
    with log.open("ab") as stream:
        return subprocess.run([sys.executable, str(CODE / script), *map(str, args)],
                              stdout=stream, stderr=subprocess.STDOUT).returncode


def task_run(args, root, suite, task, model, wave, *, stage="modern_depth"):
    function = suite == "HumanEvalFix"
    label = f"humaneval-{task.rsplit('/', 1)[1]}" if function else task
    output = root / f"{model}-{label}"
    log = output.with_suffix(output.suffix + ".log")
    if pid := args.active_processes.get(str(output)):
        # The former dispatcher handed off while this child was already running.
        while True:
            process = subprocess.run(["ps", "-p", str(pid), "-o", "stat=,command="],
                                     capture_output=True, text=True, check=False)
            if process.returncode or str(output) not in process.stdout or process.stdout.lstrip().startswith("Z"):
                break
            time.sleep(2)
    if not log.exists() and not output.exists():
        if function:
            invoke("function_repair.py", [args.function_data, task, model, args.credentials, output], log)
        else:
            invoke("commercial_agent.py", [
                "--local-docker", "--model", model, "--stage", stage, "--repeat", wave,
                "--task", args.output / "tasks" / f"{task}.json", "--credentials-env",
                args.credentials, "--output", output, "--bounded-history"], log)
    if not function:
        patch = output / "prediction.patch"
        if (output / "summary.json").is_file() and patch.is_file() and not (output / "grade").exists():
            invoke("grade_docker.py", [task, args.verified_data, output / "grade", "--patch", patch], log)
    try:
        result = read_attempt(root, model, task, suite, wave, registered_stage=stage)
    except (OSError, KeyError, ValueError, TypeError) as err:
        result = {"model": model, "issue": task, "benchmark": suite, "reason": str(err)}
    result.update(wave=wave)
    print(model, suite, wave, task, result.get("calls", "incomplete"), result.get("reason", ""), flush=True)
    return result


def plan(args):
    args.output.mkdir()
    (args.output / "tasks").mkdir()
    hashes = {}
    for task in SUITES["SWE-bench Verified"]:
        fixture = args.visible_tasks / f"{task}.json"
        contents = fixture.read_bytes()
        (args.output / "tasks" / fixture.name).write_bytes(contents)
        hashes[task] = sha256(contents).hexdigest()
    baseline = historical_counts(args.historical)
    registry = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "targets_expanded": TARGETS, "new_target_per_model": NEW_TARGET,
                "matched_core_waves_per_suite": 1, "max_waves_per_suite": len(DEPTH_REPEATS),
                "suites": SUITES, "models": list(MODERN_MODELS), "visible_task_sha256": hashes,
                "historical_attempts_sha256": sha256(args.historical.read_bytes()).hexdigest(),
                "historical_calls": {m: {s: baseline[m, s] for s in SUITES} for m in MODERN_MODELS}}
    (args.output / "plan.json").write_text(json.dumps(registry, indent=2) + "\n")
    return baseline


def arm(args, model, baseline):
    reducer = Counter()
    wave_counts = Counter()
    stagnant = Counter()
    path = args.output / model
    path.mkdir(exist_ok=True)
    terminal = path / "status.json"
    if terminal.is_file():
        return json.loads(terminal.read_text())

    def wave_path(suite, repeat):
        name = "simple" if suite == "HumanEvalFix" else "repository"
        return path / f"{name}-{repeat:02d}"

    def count_wave(suite, rows):
        wave_counts[suite] += 1
        calls = sum(r.get("calls", 0) for r in rows)
        reducer[suite] += calls
        stagnant[suite] = stagnant[suite] + 1 if not calls else 0

    def run_wave(suite):
        repeat = DEPTH_REPEATS[wave_counts[suite]]
        root = wave_path(suite, repeat)
        root.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.parallel_cases) as pool:
            rows = list(pool.map(lambda task: task_run(args, root, suite, task, model, repeat), SUITES[suite]))
        (root / "wave.json").write_text(json.dumps(rows, indent=2) + "\n")
        count_wave(suite, rows)
        print("wave", model, suite, repeat, "new", reducer[suite],
              "total", baseline[model, suite] + reducer[suite], flush=True)

    for suite in SUITES:
        for repeat in DEPTH_REPEATS:
            root = wave_path(suite, repeat)
            if (root / "wave.json").is_file():
                count_wave(suite, json.loads((root / "wave.json").read_text()))
            else:
                break
    for suite in SUITES:
        if wave_counts[suite] == 0 or (wave_counts[suite] < len(DEPTH_REPEATS)
                and wave_path(suite, DEPTH_REPEATS[wave_counts[suite]]).exists()):
            run_wave(suite)
    while True:
        gaps = {s: TARGETS[s] - baseline[model, s] - reducer[s] for s in SUITES}
        candidates = [s for s in SUITES if wave_counts[s] < len(DEPTH_REPEATS) and stagnant[s] < 2
                      and (gaps[s] > 0 or sum(reducer.values()) < NEW_TARGET)]
        if not candidates:
            break
        suite = max(candidates, key=lambda s: (gaps[s] > 0, gaps[s], s == "HumanEvalFix"))
        run_wave(suite)
    status = {"model": model, "new": dict(reducer), "waves": dict(wave_counts),
              "expanded": {s: baseline[model, s] + reducer[s] for s in SUITES}}
    terminal.write_text(json.dumps(status, indent=2) + "\n")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function_data", type=Path)
    parser.add_argument("verified_data", type=Path)
    parser.add_argument("visible_tasks", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-processes", type=Path)
    parser.add_argument("--parallel-cases", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    args.active_processes = json.loads(args.resume_processes.read_text()) if args.resume_processes else {}
    if args.resume_processes:
        original = json.loads((args.output / "plan.json").read_text())
        if sha256(args.historical.read_bytes()).hexdigest() != original["historical_attempts_sha256"]:
            raise ValueError("The original deployment ledger changed during the run")
        baseline = historical_counts(args.historical)
    else:
        baseline = plan(args)
    with ThreadPoolExecutor(max_workers=len(MODERN_MODELS)) as pool:
        runs = list(pool.map(lambda model: arm(args, model, baseline), MODERN_MODELS))
    (args.output / "status.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
