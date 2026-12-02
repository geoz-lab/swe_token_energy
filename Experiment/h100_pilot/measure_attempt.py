#!/usr/bin/env python3
"""Meter one registered execution of a trusted, prepared benchmark adapter."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request
from uuid import uuid4

from analyze_attempts import assignments
from pilot import Cuda, Meter, MODEL, OPENER, Recorder, window

CHAT_PATH = "/v1/chat/completions"
COMPLETION_PATH = "/v1/completions"
ADAPTER_POLICY_STATUSES = {"submitted", "empty_patch", "agent_timeout", "budget_stop"}


def proxy(assignment, meter, upstream, log, model, call_budget, max_tokens):
    salt = f'{assignment["attempt_id"]}-{uuid4().hex}'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, status, data):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path not in {CHAT_PATH, COMPLETION_PATH}:
                self.send_error(404)
                return
            if len(self.server.records) >= call_budget:
                self.send_json(429, b'{"error":{"message":"Attempt call budget exhausted"}}')
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8_000_000:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or body.get("stream"):
                    raise ValueError("Expected a nonstreaming chat completion")
                body.update(model=model, seed=assignment["seed"], temperature=.2,
                            max_tokens=max_tokens, cache_salt=salt)
            except (ValueError, TypeError):
                self.send_error(400)
                return
            request = Request(f"http://127.0.0.1:{upstream}{self.path}", data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
            start = meter.read()
            try:
                with OPENER.open(request, timeout=180) as response:
                    status, data = response.status, response.read()
            except HTTPError as error:
                status, data = error.code, error.read()
            except (URLError, TimeoutError):
                status, data = 504, b'{"error":{"message":"Serving request timed out"}}'
            measured = window(start, meter.read(), require_positive=False)
            usage = json.loads(data).get("usage", {}) if status == 200 else {}
            details = usage.get("prompt_tokens_details") or {}
            # A unique cache salt makes the first request cold by design.
            cached = details.get("cached_tokens")
            if status == 200 and cached is None and not self.server.records:
                cached = 0
            row = {"status": status, "prompt_tokens": usage.get("prompt_tokens"),
                   "completion_tokens": usage.get("completion_tokens"),
                   "cached_tokens": cached, "cache_salt": salt,
                   "native_usage": usage, **measured}
            self.server.records.append(row)
            log.write(**row)
            self.send_json(status, data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.records = []
    return server


def request_j(rows, boundary):
    if not rows or any(r[boundary] is None or r["status"] != 200 for r in rows):
        return None
    return sum(r[boundary] for r in rows) or None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream-port", type=int, default=8017)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--call-budget", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--wall-limit", type=int, default=1200)
    parser.add_argument("--adapter", nargs=argparse.REMAINDER, required=True,
                        help="Absolute path to the trusted adapter and its fixed arguments")
    args = parser.parse_args()
    registered = {row["attempt_id"]: row for row in assignments()}
    if args.attempt_id not in registered:
        parser.error("Unknown attempt ID")
    if not args.adapter or not Path(args.adapter[0]).is_absolute():
        parser.error("Provide an absolute executable adapter path")
    if min(args.call_budget, args.max_tokens, args.wall_limit) <= 0:
        parser.error("Attempt limits must be positive")
    # The adapter is research code supplied by the operator, never a model-generated command.
    assignment = registered[args.attempt_id]
    meter = Meter(Cuda())
    output = args.output.resolve()
    work = output / "adapter"
    output.mkdir()
    work.mkdir()
    (work / "assignment.json").write_text(json.dumps(assignment), encoding="utf-8")
    allowed_env = ("PATH", "LANG", "LC_ALL", "USER", "SCRATCH", "GROUP_HOME", "L_SCRATCH",
                   "L_SCRATCH_JOB", "SLURM_JOB_ID", "OMP_NUM_THREADS")
    env = {key: os.environ[key] for key in allowed_env if key in os.environ}
    env.update(HOME=str(work), PILOT_ASSIGNMENT=str(work / "assignment.json"),
               PILOT_ADAPTER_OUTPUT=str(work), PILOT_MODEL=args.model,
               PILOT_CALL_BUDGET=str(args.call_budget), PILOT_WALL_LIMIT_S=str(args.wall_limit))
    with Recorder(output / "calls.jsonl") as log, (output / "adapter.log").open("x") as adapter_log:
        with proxy(assignment, meter, args.upstream_port, log, args.model, args.call_budget, args.max_tokens) as server:
            env["PILOT_OPENAI_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            start = meter.read()
            try:
                process = subprocess.run(args.adapter, cwd=work, env=env,
                                         stdout=adapter_log, stderr=subprocess.STDOUT, check=False)
                end = meter.read()
            finally:
                server.shutdown()
                thread.join()
    policy = window(start, end)
    sidecar = work / "result.json"
    adapter = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    status = adapter.get("status")
    patch = work / "prediction.patch"
    row = {
        "attempt_id": args.attempt_id,
        "adapter_status": status if status in ADAPTER_POLICY_STATUSES else "infrastructure_error",
        "adapter_exit_code": process.returncode,
        "stop_reason": adapter.get("stop_reason"),
        "call_budget": args.call_budget,
        "max_tokens": args.max_tokens,
        "wall_limit_s": args.wall_limit,
        "patch_sha256": sha256(patch.read_bytes()).hexdigest() if patch.is_file() else None,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "model": args.model,
        "model_revision": os.environ.get("PILOT_MODEL_REVISION"),
        "gpu": meter.name,
        "gpu_uuid": meter.uuid,
        "calls": server.records,
        "gpu_request_j": request_j(server.records, "gpu_j"),
        "node_request_j": request_j(server.records, "node_j"),
        "gpu_policy_j": policy["gpu_j"],
        "node_policy_j": policy["node_j"],
        "policy_window": policy,
    }
    with Recorder(output / "attempt.jsonl") as log:
        log.write(**row)
    if process.returncode or row["adapter_status"] == "infrastructure_error":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
