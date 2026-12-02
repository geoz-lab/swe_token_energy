#!/usr/bin/env python3
"""Run the test-capable H100 calibration policy in offline task containers."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from calibration_meter import ATTEMPT_SECONDS, CALL_LIMIT, cohort
from commercial_agent import ACTION_REGEX, OBSERVATION, bounded_context
from docker_adapter import docker_environment

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
CONTEXT_CHARACTERS = 24_000


def post(port, token, path, *, ssh_node=None, **payload):
    if ssh_node:
        body = json.dumps(payload).encode()
        packet = (f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                  "Connection: close\r\n\r\n").encode() + body
        bridge = subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", "sherlock", "ssh", "-T", "-o", "BatchMode=yes",
             "-o", "ConnectTimeout=8", "-W", f"127.0.0.1:{port}", ssh_node],
            input=packet, capture_output=True, timeout=105,
        )
        headers, separator, data = bridge.stdout.partition(b"\r\n\r\n")
        if not separator or not headers.startswith(b"HTTP/"):
            raise RuntimeError(f"Could not reach the calibration meter through Sherlock (SSH exit {bridge.returncode})")
        status = int(headers.split(b" ", 2)[1])
        if status != 200:
            raise RuntimeError(f"Calibration metering route {path} returned HTTP {status}")
        return json.loads(data)
    request = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                      headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=100) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Calibration metering route {path} returned HTTP {error.code}") from None


class CalibrationModel:
    def __init__(self, meter_post, issue):
        self.meter_post, self.issue = meter_post, issue

    def get_template_vars(self):
        return {"model_name": MODEL}

    def serialize(self):
        return {"info": {"config": {"model": MODEL, "revision": REVISION,
                                    "context_character_limit": CONTEXT_CHARACTERS}}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        from minisweagent.models.utils.actions_text import format_observation_messages
        return format_observation_messages(outputs, observation_template=OBSERVATION,
                                           template_vars=template_vars)

    def query(self, messages, **kwargs):
        from minisweagent.models.utils.actions_text import parse_regex_actions

        contents = bounded_context(messages, CONTEXT_CHARACTERS)
        reply = self.meter_post("/v1/chat/completions", issue=self.issue, messages=contents)
        choice = reply["choices"][0]
        text = choice["message"].get("content") or ""
        actions = parse_regex_actions(text, action_regex=ACTION_REGEX, format_error_template="{{ error }}",
                                      template_kwargs={"finish_reason": choice["finish_reason"]})
        return {"role": "assistant", "content": text, "extra": {"actions": actions, "timestamp": time.time()}}


def run(task, registered, output, meter_post):
    from minisweagent.agents.default import DefaultAgent
    import yaml

    issue = registered["instance_id"]
    if (task["instance_id"], task["base_commit"]) != (issue, registered["base_commit"]):
        raise ValueError("Visible task does not match the calibration manifest")
    output.mkdir()
    config = yaml.safe_load(files("minisweagent.config.benchmarks").joinpath("swebench_backticks.yaml").read_text())
    settings = config["agent"]
    settings.update(step_limit=CALL_LIMIT, wall_time_limit_seconds=ATTEMPT_SECONDS - 90, cost_limit=0,
                    output_path=output / "trajectory.json")
    with docker_environment(registered["task_image"], output, task["base_commit"], agent_view=True) as env:
        agent = DefaultAgent(CalibrationModel(meter_post, issue), env, **settings)
        meter_post("/begin", issue=issue)
        patch_digest = None
        status = "infrastructure_error"
        try:
            outcome = agent.run(task["problem_statement"])
            submission = outcome.get("submission") or ""
            status = outcome.get("exit_status")
            if not submission and status in {"LimitsExceeded", "TimeExceeded"}:
                stopped = env.execute({"command": "git diff --no-ext-diff --binary HEAD"}, timeout=15)
                if stopped["returncode"] == 0:
                    submission = stopped["output"]
                    if submission:
                        status = "DiffAtLimit"
            if submission.strip() and status in {"Submitted", "DiffAtLimit"}:
                patch = (submission.rstrip("\n") + "\n").encode()
                (output / "prediction.patch").write_bytes(patch)
                patch_digest = sha256(patch).hexdigest()
        finally:
            trace = meter_post("/finish", issue=issue, status=status, patch_sha256=patch_digest)
            (output / "attempt.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            print(f"{issue}: {status}, {len(trace['calls'])} requests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visible_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("token_file", type=Path)
    parser.add_argument("--port", type=int, default=44682)
    parser.add_argument("--ssh-node", help="Node currently assigned to the user's calibration job")
    args = parser.parse_args()
    if version("mini-swe-agent") != "2.4.2":
        raise RuntimeError("The policy requires mini-SWE-agent 2.4.2")
    if args.ssh_node and not re.fullmatch(r"sh\d+-\d+n\d+(?:\.int)?", args.ssh_node):
        parser.error("Expected the assigned Sherlock compute hostname")
    session_token = args.token_file.read_text().strip()

    def meter_post(path, **payload):
        return post(args.port, session_token, path, ssh_node=args.ssh_node, **payload)

    ready = meter_post("/ready")
    if ("H100" not in ready["gpu"] or ready["model"] != MODEL or ready["revision"] != REVISION):
        raise RuntimeError("The live meter does not match the pinned H100 setup")
    args.output.mkdir(exist_ok=True)
    for name, assignment in cohort().items():
        if name in ready["finished"]:
            continue
        visible = json.loads((args.visible_dir / f"{name}.json").read_text())
        run(visible, assignment, args.output / name, meter_post)
