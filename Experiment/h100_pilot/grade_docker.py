#!/usr/bin/env python3
"""Validate a registered issue or grade one submitted patch in offline Docker."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess

from docker_adapter import docker_environment
from extract_task import DATASET_SHA256, MANIFEST

GRADER_VERSION = "4.1.0"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PYTEST_PROGRESS = re.compile(r"[ \t]+\[\s*\d+%\][ \t]*$", re.MULTILINE)


def patch_paths(patch):
    from unidiff import PatchSet

    return {path[2:] if path.startswith(("a/", "b/")) else path
            for file in PatchSet(patch) for path in (file.source_file, file.target_file)
            if path != "/dev/null"}


def grade(task, spec, image, work, patch=None):
    from swebench.harness.grading import get_logs_eval, test_passed

    work.mkdir()
    script = work / "evaluate.sh"
    evaluation_script = spec.eval_script
    if task["repo"] == "sphinx-doc/sphinx":
        # The default dot output omits the passing node IDs required by the grader.
        evaluation_script = re.sub(r"^(tox [^\n]*? -- )", r"\1-vv ", evaluation_script, flags=re.M)
    script.write_text(evaluation_script, encoding="utf-8")
    with docker_environment(image, work, task["base_commit"]) as env:
        subprocess.run(["docker", "cp", str(script), f"{env.container_id}:/tmp/evaluate.sh"], check=True)
        if patch is not None:
            staged_patch = work / "candidate.patch"
            staged_patch.write_text(patch, encoding="utf-8")
            subprocess.run(["docker", "cp", str(staged_patch), f"{env.container_id}:/tmp/candidate.patch"], check=True)
            apply = env.execute({"command": "git apply --check /tmp/candidate.patch && git apply /tmp/candidate.patch"})
            if apply["returncode"]:
                (work / "apply.log").write_text(apply["output"], encoding="utf-8")
                return {"status": "unappliable_patch"}
        evaluation = env.execute({"command": "PIP_NO_INDEX=1 bash /tmp/evaluate.sh"}, timeout=300)
    log = work / "output.log"
    normalized = ANSI_ESCAPE.sub("", evaluation["output"])
    if task["repo"] == "sphinx-doc/sphinx":
        normalized = PYTEST_PROGRESS.sub("", normalized)
    log.write_text(normalized, encoding="utf-8")
    observed, markers = get_logs_eval(spec, str(log))
    required = spec.FAIL_TO_PASS + spec.PASS_TO_PASS
    complete = evaluation["returncode"] == 0 and markers and all(case in observed for case in required)
    accepted = complete and all(test_passed(case, observed) for case in required)
    return {"status": "accepted" if accepted else "rejected" if complete else "incomplete_grading",
            "all_markers_present": markers, "exit_status": evaluation["returncode"], "num_observed": len(observed),
            "fail_to_pass_passed": sum(test_passed(case, observed) for case in spec.FAIL_TO_PASS),
            "fail_to_pass_failed": sum(observed.get(case) == "FAILED" for case in spec.FAIL_TO_PASS),
            "fail_to_pass_required": len(spec.FAIL_TO_PASS),
            "pass_to_pass_passed": sum(test_passed(case, observed) for case in spec.PASS_TO_PASS),
            "pass_to_pass_required": len(spec.PASS_TO_PASS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue")
    parser.add_argument("dataset", type=Path, help="Pinned Verified parquet archive")
    parser.add_argument("output", type=Path, help="New directory for independent grading")
    parser.add_argument("--patch", type=Path, help="Candidate patch. Omit for a clean and reference validation.")
    args = parser.parse_args()

    if version("swebench") != GRADER_VERSION:
        raise RuntimeError(f"This dataset needs the pinned SWE-bench {GRADER_VERSION} grader")
    if sha256(args.dataset.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Dataset does not match the registered snapshot")

    import pyarrow.parquet as pq
    from swebench.harness.test_spec.test_spec import make_test_spec
    from unidiff.errors import UnidiffParseError

    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        [registered] = [row for row in csv.DictReader(stream) if row["instance_id"] == args.issue]
    [task] = pq.read_table(args.dataset, filters=[("instance_id", "=", args.issue)]).to_pylist()
    if registered["base_commit"] != task["base_commit"]:
        raise ValueError("The grading environment must start at the registered base")
    image = registered["task_image"]
    spec = make_test_spec(task)
    out = args.output.resolve()
    out.mkdir()
    result = {"dataset_sha256": DATASET_SHA256, "grade_harness": GRADER_VERSION,
              "issue": args.issue, "base_commit": task["base_commit"], "task_image": image}
    if args.patch is None:
        base = grade(task, spec, image, out / "base")
        reference = grade(task, spec, image, out / "reference", task["patch"])
        passed = (base["status"] == "rejected" and base["fail_to_pass_passed"] < base["fail_to_pass_required"]
                  and base["pass_to_pass_passed"] == base["pass_to_pass_required"]
                  and reference["status"] == "accepted")
        result.update(checks={"base": base, "reference": reference}, passed=passed)
    else:
        patch = args.patch.read_text(encoding="utf-8")
        grader_paths = patch_paths(task["test_patch"])
        try:
            submitted_paths = patch_paths(patch)
        except UnidiffParseError:
            outcome = {"status": "unappliable_patch"}
        else:
            if grader_paths & submitted_paths:
                outcome = {"status": "changes_grading_assets"}
            elif not submitted_paths:
                outcome = {"status": "empty_patch" if not patch.strip() else "unappliable_patch"}
            else:
                outcome = grade(task, spec, image, out / "candidate", patch)
        result.update(**outcome, candidate_sha256=sha256(args.patch.read_bytes()).hexdigest())
        passed = result["status"] != "incomplete_grading"
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
