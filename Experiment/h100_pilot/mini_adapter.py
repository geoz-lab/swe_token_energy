#!/usr/bin/env python3
"""Run the pinned mini-SWE-agent harness in a prepared offline task sandbox."""

import argparse
import json
import os
from pathlib import Path
import re
import time


def checkout_task(environment, base_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        raise ValueError("Expected the registered 40-digit base commit")
    # The benchmark image can start at an environment setup revision.
    base = environment.execute({"command": 'set -eu; test -z "$(git status --porcelain)"; '
                               f"git checkout --quiet --detach {base_commit}; "
                               f'test "$(git rev-parse HEAD)" = {base_commit}; '
                               'test -z "$(git status --porcelain)"'})
    if base["returncode"]:
        detail = base["output"].strip() or base["exception_info"]
        raise RuntimeError(f"Offline checkout of {base_commit} exited {base['returncode']}: {detail[:1000]}")


def prepare_environment(sandbox_path, work, base_commit):
    from minisweagent.environments.singularity import SingularityEnvironment

    sandbox = sandbox_path.resolve(strict=True)
    scratch = Path(os.environ["L_SCRATCH_JOB"]).resolve(strict=True)
    if not sandbox.is_relative_to(scratch) or sandbox == scratch or not sandbox.is_dir():
        raise ValueError("Use a fresh writable sandbox inside job-local scratch")

    class PreparedEnvironment(SingularityEnvironment):
        def _build_sandbox(self):
            return sandbox

        def cleanup(self):
            # The Slurm-local workspace is owned by the launcher.
            pass

        def execute(self, action, cwd="", *, timeout=None):
            start = time.monotonic_ns()
            try:
                return super().execute(action, cwd, timeout=timeout)
            finally:
                with (work / "tools.jsonl").open("a") as stream:
                    print(json.dumps({"start_ns": start, "end_ns": time.monotonic_ns()}), file=stream)

    env = PreparedEnvironment(
        image=str(sandbox), cwd="/testbed", timeout=60, executable="apptainer",
        exec_args=["--containall", "--no-home", "--cleanenv", "--no-mount", "hostfs,bind-paths,cwd",
                   "--net", "--network", "none", "--fakeroot"],
        env={"PAGER": "cat", "MANPAGER": "cat"},
    )
    checkout_task(env, base_commit)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True, help="Visible issue metadata JSON")
    parser.add_argument("--sandbox", type=Path, required=True, help="Fresh node-local Apptainer sandbox")
    args = parser.parse_args()

    from importlib.metadata import version
    from importlib.resources import files

    from litellm import ContextWindowExceededError
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models.litellm_model import LitellmModel
    import yaml

    if version("mini-swe-agent") != "2.4.2":
        raise RuntimeError("This adapter requires mini-swe-agent 2.4.2")
    work = Path(os.environ["PILOT_ADAPTER_OUTPUT"])
    assignment = json.loads(Path(os.environ["PILOT_ASSIGNMENT"]).read_text())
    task = json.loads(args.task.read_text())
    for field in ("instance_id", "base_commit"):
        if task[field] != assignment[field]:
            raise ValueError(f"Task {field} does not match the registered assignment")
    env = prepare_environment(args.sandbox, work, assignment["base_commit"])
    config = yaml.safe_load(files("minisweagent.config.benchmarks").joinpath("swebench.yaml").read_text())
    model = LitellmModel(
        model_name="openai/" + os.environ["PILOT_MODEL"], cost_tracking="ignore_errors",
        model_kwargs={"api_base": os.environ["PILOT_OPENAI_BASE_URL"], "api_key": "local-pilot",
                      "timeout": 190, "num_retries": 0},
    )
    agent_settings = config["agent"]
    agent_settings.update(
        step_limit=int(os.environ["PILOT_CALL_BUDGET"]), cost_limit=0,
        wall_time_limit_seconds=int(os.environ["PILOT_WALL_LIMIT_S"]),
        output_path=work / "trajectory.json",
    )
    agent = DefaultAgent(model, env, **agent_settings)
    try:
        result = agent.run(task["problem_statement"])
    except ContextWindowExceededError:
        result = {"exit_status": "LimitsExceeded"}
    exit_status = result.get("exit_status")
    patch = (result.get("submission") or "").strip()
    if exit_status == "Submitted" and patch:
        (work / "prediction.patch").write_text(patch + "\n")
        status = "submitted"
    elif exit_status == "LimitsExceeded":
        status = "budget_stop"
    elif exit_status == "TimeExceeded":
        status = "agent_timeout"
    elif exit_status in ("Submitted", "RepeatedFormatError"):
        status = "empty_patch"
    else:
        raise RuntimeError(f"Unexpected harness status: {exit_status}")
    (work / "result.json").write_text(json.dumps({"status": status, "mini_exit_status": exit_status}))


if __name__ == "__main__":
    main()
