#!/usr/bin/env python3
"""Meter a fixed H100 calibration cohort driven by an attended local client."""

import argparse
import csv
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request
from uuid import uuid4

from extract_task import MANIFEST
from pilot import Cuda, Meter, OPENER, Recorder, window

CALL_LIMIT = 40
OUTPUT_LIMIT = 1536
ATTEMPT_SECONDS = 900
SEED = 101


def cohort():
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return {row["instance_id"]: row for row in csv.DictReader(stream)
                if row["split"] == "calibration"}


def serve(output, token, model, revision, port, upstream, lifetime):
    registered = cohort()
    finished = set()
    active = None
    meter = Meter(Cuda())
    deadline = time.monotonic() + lifetime

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def dispatch(self, payload):
            nonlocal active
            if self.path == "/ready":
                return self.respond({"gpu": meter.name, "model": model, "revision": revision,
                                     "finished": sorted(finished)})
            if self.path == "/begin":
                issue = payload.get("issue")
                if issue not in registered or issue in finished or active is not None:
                    return self.respond({"error": "Unexpected calibration assignment"}, 409)
                directory = output / issue
                directory.mkdir()
                active = {"issue": issue, "start": meter.read(), "calls": [],
                          "salt": uuid4().hex, "directory": directory,
                          "deadline": time.monotonic() + ATTEMPT_SECONDS}
                return self.respond({"issue": issue})
            if active is None or payload.pop("issue", None) != active["issue"]:
                return self.respond({"error": "Calibration assignment is inactive"}, 409)
            if self.path == "/finish":
                policy = window(active["start"], meter.read())
                calls = active["calls"]
                row = {
                    "attempt_id": f'{active["issue"]}:{SEED}', "job_id": os.environ["SLURM_JOB_ID"],
                    "adapter_status": payload.get("status"), "patch_sha256": payload.get("patch_sha256"),
                    "gpu": meter.name, "gpu_uuid": meter.uuid, "model": model,
                    "model_revision": revision, "calls": calls, "policy_window": policy,
                    "gpu_policy_j": policy["gpu_j"],
                    "gpu_request_j": sum(r["gpu_j"] for r in calls) if calls else None,
                }
                with Recorder(active["directory"] / "attempt.jsonl") as log:
                    log.write(**row)
                finished.add(active["issue"])
                active = None
                return self.respond(row)
            if self.path != "/v1/chat/completions":
                return self.respond({"error": "Unknown calibration route"}, 404)
            if len(active["calls"]) >= CALL_LIMIT or time.monotonic() >= active["deadline"]:
                return self.respond({"error": "Calibration budget exhausted"}, 429)
            body = {"messages": payload["messages"], "model": model, "max_tokens": OUTPUT_LIMIT,
                    "temperature": .2, "seed": SEED, "cache_salt": active["salt"]}
            request = Request(f"http://127.0.0.1:{upstream}/v1/chat/completions",
                              data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            start = meter.read()
            try:
                with OPENER.open(request, timeout=90) as response:
                    data, status = json.load(response), response.status
            except HTTPError as error:
                data, status = {"error": f"vLLM returned HTTP {error.code}"}, error.code
            except (URLError, TimeoutError, ValueError):
                data, status = {"error": "vLLM did not return a usable response"}, 504
            measured = window(start, meter.read(), require_positive=False)
            usage = data.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if status == 200 and cached is None and not active["calls"]:
                cached = 0
            row = {"request": len(active["calls"]) + 1, "status": status, "native_usage": usage,
                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                   "cached_tokens": cached, "request_sha256": sha256(request.data).hexdigest(), **measured}
            with (active["directory"] / "calls.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log)
            active["calls"].append(row)
            self.respond(data, status)

        def do_POST(self):
            if not compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Unexpected request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Unexpected request format")
                self.dispatch(payload)
            except (ValueError, KeyError, TypeError):
                self.respond({"error": "Invalid calibration operation"}, 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.timeout = 2
        print(f"Calibration meter ready at 127.0.0.1:{port}", flush=True)
        while finished != registered.keys() and time.monotonic() < deadline:
            server.handle_request()
    return 0 if finished == registered.keys() else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("token_file", type=Path)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("port", type=int)
    parser.add_argument("upstream", type=int)
    parser.add_argument("lifetime", type=int)
    args = parser.parse_args()
    raise SystemExit(serve(args.output, args.token_file.read_text().strip(), args.model, args.revision,
                           args.port, args.upstream, args.lifetime))
