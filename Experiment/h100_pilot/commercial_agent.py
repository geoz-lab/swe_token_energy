#!/usr/bin/env python3
"""Run one capped attempt on a registered public maintenance issue."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

from commercial_endpoints import AnthropicEndpoint, GeminiEndpoint, OpenAIEndpoint
from commercial_plan import INPUT_PER_ATTEMPT, OUTPUT_PER_ATTEMPT, assignments

PER_CALL_INPUT = 32_000
PER_CALL_OUTPUT = 4_096
ACTION_REGEX = r"```mswea_bash_command\s*\n(.*?)\n```"
OBSERVATION = "<returncode>{{ output.returncode }}</returncode>\n<output>{{ output.output }}</output>"
ENDPOINTS = {"Anthropic": (AnthropicEndpoint, ("ANTHROPIC_API_KEY",)),
             "Gemini": (GeminiEndpoint, ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
             "OpenAI": (OpenAIEndpoint, ("OPENAI_API_KEY",))}


def bounded_context(messages, limit):
    visible = [{"role": row["role"], "content": row["content"]}
               for row in messages if row["role"] in {"system", "user", "assistant"}]
    header = visible[:2]
    remaining = limit - sum(len(row["content"]) for row in header)
    tail = []
    for row in reversed(visible[2:]):
        remaining -= len(row["content"])
        if remaining < 0:
            break
        tail.append(row)
    return header + list(reversed(tail))


class CommercialAgentModel:
    def __init__(self, endpoint, output, *, context_characters=None, input_limit=INPUT_PER_ATTEMPT,
                 output_limit=OUTPUT_PER_ATTEMPT, call_limit=40):
        self.endpoint = endpoint
        self.model = endpoint.model
        self.output = output
        self.calls = 0
        self.input_tokens = self.generated_tokens = 0
        self.context_characters = context_characters
        self.input_limit = input_limit
        self.output_limit = output_limit
        self.call_limit = call_limit

    def get_template_vars(self):
        return {"model_name": self.model}

    def serialize(self):
        return {"info": {"config": {"model": self.model, "thinking_level": "medium",
                                    "per_call_input_cap": PER_CALL_INPUT}}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        from minisweagent.models.utils.actions_text import format_observation_messages
        return format_observation_messages(outputs, observation_template=OBSERVATION,
                                           template_vars=template_vars)

    def budget_stop(self, message):
        from minisweagent.exceptions import LimitsExceeded
        raise LimitsExceeded({"role": "exit", "content": message,
                              "extra": {"exit_status": "LimitsExceeded", "submission": ""}})

    def query(self, messages, **kwargs):
        from minisweagent.models.utils.actions_text import parse_regex_actions
        if self.calls >= self.call_limit:
            self.budget_stop("Model-call limit reached")
        if self.context_characters is not None:
            messages = bounded_context(messages, self.context_characters)
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": m["role"], "content": m["content"]}
                    for m in messages if m["role"] in ("assistant", "user")]
        # Reserve overhead for provider-reported thinking and framing tokens.
        framing_reserve = 512 if isinstance(self.endpoint, GeminiEndpoint) else 0
        output_budget = min(PER_CALL_OUTPUT, self.output_limit - self.generated_tokens - framing_reserve)
        if output_budget < 512:
            self.budget_stop("Cumulative generated-token budget reached")
        payload = self.endpoint.request(system, contents, output_budget)
        estimate = self.endpoint.count(payload)
        if type(estimate) is not int or estimate <= 0:
            raise ValueError("Token preflight did not return a positive integer count")
        reserve = math.ceil(1.10 * estimate) + 512 if framing_reserve else math.ceil(1.05 * estimate) + 128
        if reserve > PER_CALL_INPUT or self.input_tokens + reserve > self.input_limit:
            self.budget_stop("Cumulative or per-call input-token budget reached")

        self.calls += 1
        started = time.monotonic()
        returned, status, text, usage, counts = self.endpoint.generate(payload)
        elapsed = time.monotonic() - started
        self.input_tokens += counts["input_tokens"]
        self.generated_tokens += counts["generated_tokens"]
        print(json.dumps({"request": self.calls, "requested_model": self.model,
                          "returned_model": returned, "finish_reason": status, "wall_s": elapsed,
                          "input_count_before_request": estimate, "output_budget": output_budget,
                          "native_usage": usage, **counts}), file=self.output, flush=True)
        if returned != self.model and not (returned and returned.startswith(self.model + "-")):
            raise RuntimeError("Returned model version does not match the registered family")
        if counts["input_tokens"] > reserve or counts["generated_tokens"] > output_budget + framing_reserve:
            raise RuntimeError("Measured usage exceeded the reservation. Further dispatches stopped.")
        actions = parse_regex_actions(text, action_regex=ACTION_REGEX,
                                      format_error_template="{{ error }}", template_kwargs={"finish_reason": status})
        return {"role": "assistant", "content": text, "extra": {"actions": actions, "timestamp": time.time()}}


def run_agent(env, endpoint, task, work, *, context_characters=None, input_limit=INPUT_PER_ATTEMPT,
              output_limit=OUTPUT_PER_ATTEMPT, call_limit=40, wall_limit=1200):
    from importlib.metadata import version
    from importlib.resources import files
    from minisweagent.agents.default import DefaultAgent
    import yaml

    if version("mini-swe-agent") != "2.4.2":
        raise RuntimeError("Use mini-SWE-agent 2.4.2")
    config = yaml.safe_load(files("minisweagent.config.benchmarks").joinpath("swebench_backticks.yaml").read_text())
    settings = config["agent"]
    settings.update(step_limit=call_limit, wall_time_limit_seconds=wall_limit, cost_limit=0,
                    output_path=work / "trajectory.json")
    with (work / "native-usage.jsonl").open("x", encoding="utf-8") as usage:
        model = CommercialAgentModel(endpoint, usage, context_characters=context_characters, input_limit=input_limit,
                                     output_limit=output_limit, call_limit=call_limit)
        outcome = DefaultAgent(model, env, **settings).run(task["problem_statement"])
    submission = outcome.get("submission") or ""
    if submission.strip() and outcome.get("exit_status") == "Submitted":
        (work / "prediction.patch").write_text(submission.rstrip("\n") + "\n", encoding="utf-8")
    return {"harness_status": outcome.get("exit_status"), "calls": model.calls,
            "input_tokens": model.input_tokens, "generated_tokens": model.generated_tokens,
            "context_characters": context_characters,
            "patch_pending_independent_grading": (work / "prediction.patch").is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", choices=("screen", "modern_screen", "modern_expansion", "modern_depth", "modern_breadth"), default="screen")
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--task", type=Path, required=True)
    environment = parser.add_mutually_exclusive_group(required=True)
    environment.add_argument("--sandbox", type=Path)
    environment.add_argument("--local-docker", action="store_true")
    parser.add_argument("--credentials-env", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounded-history", action="store_true")
    args = parser.parse_args()

    from dotenv import dotenv_values
    from docker_adapter import docker_environment
    from mini_adapter import prepare_environment

    if args.sandbox and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use the Apptainer task sandbox inside a Sherlock allocation")
    task = json.loads(args.task.read_text(encoding="utf-8"))
    [registered] = [row for row in assignments() if row["stage"] == args.stage
                    and (row["model"], row["issue"], row["repeat"])
                    == (args.model, task["instance_id"], args.repeat)]
    if task["base_commit"] != registered["base_commit"]:
        raise ValueError("Visible task metadata disagrees with the registered base commit")
    credentials = dotenv_values(args.credentials_env, interpolate=False)
    endpoint_type, variables = ENDPOINTS[registered["provider"]]
    key = next((credentials[name] for name in variables if credentials.get(name)), None)
    if not key:
        raise RuntimeError(f"Project credential for {registered['provider']} is missing")
    work = args.output.resolve()
    work.mkdir(parents=False)
    env_context = (docker_environment(registered["task_image"], work, task["base_commit"], agent_view=args.bounded_history)
                   if args.local_docker else nullcontext(prepare_environment(args.sandbox, work, task["base_commit"])))
    with env_context as env:
        result = run_agent(env, endpoint_type(args.model, key), task, work,
                           context_characters=24_000 if args.bounded_history else None)
    summary = {**registered, "execution_environment": "docker-linux-amd64" if args.local_docker else "sherlock-apptainer",
               **result}
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
