#!/usr/bin/env python3
"""Run and grade two pinned HumanEvalFix tasks under the same commercial policy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from commercial_agent import ENDPOINTS, run_agent
from commercial_plan import MODERN_MODELS
from docker_adapter import offline_environment
from grade_docker import patch_paths

DATASET_REVISION = "f77fd1bea1eae17842ecbcae7da2a98a89166c61"
DATASET_SHA256 = "ed5f15d789156e21222bfcd556c425a39042355c84ae1e8b058abd6a3d7f8075"
IMAGE = "python@sha256:5f0cc9bc924d72614831d2b1575de5d7c4114609a0d42ca60dfc2f0abca10dd6"
ISSUES = ("Python/0", "Python/1")
ADDITIONAL_ISSUES = ("Python/2", "Python/3")
BREADTH_ISSUES = ISSUES + ADDITIONAL_ISSUES + tuple(f"Python/{i}" for i in (
    4, 12, 20, 31, 45, 52, 60, 67, 73, 79, 85, 93, 100, 108, 115, 120, 128, 137, 148, 160,
))


def stage(env, folder, name, text):
    file = folder / name
    file.write_text(text, encoding="utf-8")
    subprocess.run(["docker", "cp", str(file), f"{env.container_id}:/testbed/{name}"],
                   check=True, timeout=30)


def run_checked(env, command):
    result = env.execute({"command": command}, timeout=30)
    if result["returncode"] != 0:
        raise RuntimeError(f"Benchmark fixture command failed: {command}")


def initialize(env, folder, source):
    stage(env, folder, "solution.py", source)
    run_checked(env, "git init -q && git add solution.py && "
                     "git -c user.name=Benchmark -c user.email=benchmark@localhost commit -qm base")


def check(env, folder, tests):
    stage(env, folder, "official_tests.py", "from solution import *\n" + tests + "\n")
    return env.execute({"command": "python -I -B -c 'import sys; sys.path.insert(0,\"/testbed\"); "
                                   "import official_tests'"},
                       timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("issue", choices=BREADTH_ISSUES)
    parser.add_argument("model", choices=MODERN_MODELS)
    parser.add_argument("credentials_env", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grade-existing", action="store_true",
                        help="Recover the original submitted diff from saved native traces and grade it")
    args = parser.parse_args()

    from dotenv import dotenv_values
    import pyarrow.parquet as pq
    from unidiff.errors import UnidiffParseError

    if sha256(args.dataset.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("HumanEvalPack file does not match the pinned dataset")
    [task] = pq.read_table(args.dataset, filters=[("task_id", "=", args.issue)]).to_pylist()
    visible = {"problem_statement": (
        "Repair the buggy Python function in solution.py. Keep the function signature and follow "
        "its docstring. The examples in that docstring describe expected behavior. "
        "Submit a git diff that changes only solution.py."
    )}
    broken = task["prompt"] + task["buggy_solution"]
    reference = task["prompt"] + task["canonical_solution"]
    output = args.output.resolve()
    output.mkdir(exist_ok=args.grade_existing)
    baseline = output / "baseline"
    baseline.mkdir(exist_ok=args.grade_existing)
    if not (baseline / "passed").is_file():
        with offline_environment(IMAGE, baseline) as env:
            initialize(env, baseline, broken)
            failed_base = check(env, baseline, task["test"])
            stage(env, baseline, "solution.py", reference)
            passed_reference = check(env, baseline, task["test"])
        trace = failed_base["output"]
        task_failure = "AssertionError" in trace or 'File "/testbed/solution.py"' in trace
        if failed_base["returncode"] != 1 or not task_failure or passed_reference["returncode"] != 0:
            raise ValueError("HumanEvalFix clean-base and reference checks failed")
        (baseline / "passed").touch()

    work = output / "attempt"
    patch = work / "prediction.patch"
    if args.grade_existing:
        if (output / "summary.json").exists():
            raise ValueError("A completed attempt grade already exists")
        trajectory = json.loads((work / "trajectory.json").read_text())
        summary = trajectory["messages"][-1]["extra"]
        usage = [json.loads(line) for line in (work / "native-usage.jsonl").read_text().splitlines()]
        if summary["exit_status"] not in {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"} or not usage:
            raise ValueError("Only complete attempts can be recovered for grading")
        saved = summary["submission"]
        if saved.strip():
            patch.write_text(saved.rstrip("\n") + "\n", encoding="utf-8")
        result = {"harness_status": summary["exit_status"], "calls": len(usage),
                  "input_tokens": sum(row["input_tokens"] for row in usage),
                  "generated_tokens": sum(row["generated_tokens"] for row in usage),
                  "context_characters": 24_000, "patch_pending_independent_grading": patch.is_file()}
    else:
        variables = dotenv_values(args.credentials_env, interpolate=False)
        endpoint, keys = ENDPOINTS[MODERN_MODELS[args.model][0]]
        key = next(variables[name] for name in keys if variables.get(name))
        work.mkdir()
        with offline_environment(IMAGE, work) as env:
            initialize(env, work, broken)
            result = run_agent(env, endpoint(args.model, key), visible, work, context_characters=24_000)
    adjudication = "no_patch"
    if patch.is_file():
        try:
            paths = patch_paths(patch.read_text())
        except UnidiffParseError:
            paths = set()
        if paths != {"solution.py"}:
            adjudication = "unappliable_patch"
        else:
            grade = output / "grade"
            grade.mkdir()
            with offline_environment(IMAGE, grade) as env:
                initialize(env, grade, broken)
                stage(env, grade, "candidate.patch", patch.read_text())
                applied = env.execute({"command": "git apply --check candidate.patch && git apply candidate.patch"})
                if applied["returncode"] != 0:
                    adjudication = "unappliable_patch"
                else:
                    evaluated = check(env, grade, task["test"])
                    adjudication = "accepted" if evaluated["returncode"] == 0 else "rejected"
                    (grade / "test-output.txt").write_text(evaluated["output"], encoding="utf-8")
    result.update(model=args.model, issue=args.issue, benchmark="HumanEvalFix", grading=adjudication,
                  dataset_revision=DATASET_REVISION, dataset_sha256=DATASET_SHA256, image=IMAGE)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
