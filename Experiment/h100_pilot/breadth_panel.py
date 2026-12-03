#!/usr/bin/env python3
"""Freeze and run one matched attempt per endpoint and benchmark task."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from commercial_plan import BREADTH_ISSUES, MODERN_MODELS, TASKS
from function_repair import BREADTH_ISSUES as FUNCTION_ISSUES
from repeat_panel import invoke, task_run

SUITES = {"SWE-bench Verified": BREADTH_ISSUES, "HumanEvalFix": FUNCTION_ISSUES}
MODELS = tuple(sorted(MODERN_MODELS, key=lambda name: MODERN_MODELS[name][0] != "Gemini"))
STAGE = "modern_breadth"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(args):
    args.output.mkdir(exist_ok=True)
    visible = args.output / "tasks"
    visible.mkdir(exist_ok=True)
    for issue in BREADTH_ISSUES:
        fixture = visible / f"{issue}.json"
        if not fixture.exists() and invoke("extract_task.py", [issue, args.verified_data, fixture],
                                           visible / f"{issue}.log"):
            raise RuntimeError(f"Could not freeze the visible prompt for {issue}")
    manifest = {"models": list(MODELS), "suites": {name: list(tasks) for name, tasks in SUITES.items()},
                "function_data_sha256": digest(args.function_data), "verified_data_sha256": digest(args.verified_data),
                "task_registry_sha256": digest(TASKS),
                "prompts": {f.name: digest(f) for f in sorted(visible.glob("*.json"))}}
    plan = args.output / "plan.json"
    if plan.exists():
        saved = json.loads(plan.read_text())
        if {k: saved[k] for k in manifest} != manifest:
            raise ValueError("The frozen breadth assignment or its inputs changed")
    else:
        manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
        plan.write_text(json.dumps(manifest, indent=2) + "\n")


def run(args):
    queues = {model: deque((suite, issue) for suite, issues in SUITES.items() for issue in issues)
              for model in MODELS}
    roots = {suite: args.output / name for suite, name in zip(SUITES, ("repository", "function"))}
    for directory in roots.values():
        directory.mkdir(exist_ok=True)
    active = Counter()
    in_flight, results = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while in_flight or any(queues.values()):
            for _ in range(args.per_endpoint):
                for model in MODELS:
                    if len(in_flight) >= args.workers or active[model] >= args.per_endpoint or not queues[model]:
                        continue
                    suite, task = queues[model].popleft()
                    future = pool.submit(task_run, args, roots[suite], suite, task, model, 1, stage=STAGE)
                    in_flight[future] = model
                    active[model] += 1
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                active[in_flight.pop(future)] -= 1
                results.append(future.result())
    return sorted(results, key=lambda row: (row["model"], row["benchmark"], row["issue"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function_data", type=Path)
    parser.add_argument("verified_data", type=Path)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=18)
    parser.add_argument("--per-endpoint", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--resume-processes", type=Path)
    args = parser.parse_args()
    args.active_processes = json.loads(args.resume_processes.read_text()) if args.resume_processes else {}
    freeze(args)
    if not args.freeze_only:
        results = run(args)
        (args.output / "assignments.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
