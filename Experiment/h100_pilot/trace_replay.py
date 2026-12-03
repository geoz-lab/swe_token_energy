#!/usr/bin/env python3
"""Replay calibration request shapes using synthetic token IDs and metered H100 windows."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random

from pilot import Cuda, Meter, MODEL, Recorder, completion, token_ids, window
from summarize import check_call, check_window

DESIGN_SEED = 20261202
BLOCKS = 2


def build_manifest(source):
    with Path(__file__).with_name("tasks.csv").open(newline="", encoding="utf-8") as stream:
        tasks = {row["instance_id"]: row["repo"] for row in csv.DictReader(stream)
                 if row["split"] == "calibration"}
    shapes = []
    for issue, repository in sorted(tasks.items()):
        previous_end = 0
        with (source / issue / "calls.jsonl").open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                row = json.loads(line)
                previous_end = check_window(row, previous_end)
                prompt, cached, output = (row[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens"))
                usage = row["native_usage"]
                if (row["request"] != index or row["status"] != 200
                        or (prompt, output) != (usage["prompt_tokens"], usage["completion_tokens"])
                        or usage["total_tokens"] != prompt + output
                        or not 0 <= cached < prompt or cached % 16 or output < 1):
                    raise ValueError(f"Invalid source shape for {issue}, request {index}")
                shapes.append({"issue": issue, "repo": repository, "request": index,
                               "prompt": prompt, "cached": cached, "output": output})
    if len(tasks) != 8 or len(shapes) != 293 or {row["issue"] for row in shapes} != tasks.keys():
        raise ValueError("Expected the complete eight-issue calibration cohort")
    return {"source_job": "54483113", "blocks": BLOCKS, "seed": DESIGN_SEED, "shapes": shapes}


def schedules(manifest):
    for block in range(manifest["blocks"]):
        rng = random.Random(manifest["seed"] + block)
        cases = [(row, 0) for row in manifest["shapes"]]
        cases.extend((row, row["cached"]) for row in manifest["shapes"] if row["cached"])
        rng.shuffle(cases)
        yield block, cases


def read_cached(usage):
    details = usage.get("prompt_tokens_details") or {}
    return details.get("cached_tokens", 0) or 0


def replay(manifest_path, output, port, model):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    meter = Meter(Cuda(), "H100")
    with Recorder(output) as trace:
        trace.write(kind="metadata", model=model, revision=os.environ["PILOT_MODEL_REVISION"],
                    job_id=os.environ["SLURM_JOB_ID"], device=meter.name, driver=meter.driver,
                    gpu_uuid=meter.uuid, power_limit_w=meter.power_limit_w,
                    manifest_sha256=sha256(raw).hexdigest())
        for block, cases in schedules(manifest):
            for index, (shape, target) in enumerate(cases):
                # Give the two cache conditions for a source call identical token IDs.
                rng = random.Random(f"{manifest['seed']}:{block}:{shape['issue']}:{shape['request']}")
                prompt = token_ids(rng, shape["prompt"])
                salt = f"trace-{block}-{index}"
                if target:
                    suffix = token_ids(rng, shape["prompt"] - target)
                    if suffix[0] == prompt[target]:
                        suffix[0] = 256 if suffix[0] != 256 else 257
                    completion(port, model, prompt[:target] + suffix, 1, DESIGN_SEED, salt)
                start = meter.read()
                result = completion(port, model, prompt, shape["output"], DESIGN_SEED, salt)
                measured = window(start, meter.read())
                actual = read_cached(result["usage"])
                if actual != target:
                    raise RuntimeError(f"Cache verification failed at block {block} request {index}: "
                                       f"expected {target}, got {actual}")
                trace.write(kind="request", block=block, index=index, issue=shape["issue"],
                            request=shape["request"], target_cached=target, **measured, **result)


def validate(path, manifest_path):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if (meta["kind"] != "metadata" or meta["manifest_sha256"] != sha256(raw).hexdigest()
                or meta["model"] != MODEL or "H100" not in meta["device"]):
            raise ValueError("Unexpected replay metadata")
        rows = []
        previous = 0
        for block, cases in schedules(manifest):
            for index, (shape, target) in enumerate(cases):
                record = json.loads(next(stream, "{}"))
                if (record.get("kind"), record.get("block"), record.get("index"), record.get("issue"),
                    record.get("request"), record.get("target_cached")) != (
                        "request", block, index, shape["issue"], shape["request"], target):
                    raise ValueError(f"Missing or misordered replay request {(block, index)}")
                usage = record["usage"]
                if (usage["prompt_tokens"], read_cached(usage), usage["completion_tokens"]) != (
                        shape["prompt"], target, shape["output"]):
                    raise ValueError("Replay request shape differs from the manifest")
                previous = check_window(record, previous)
                check_call(record)
                rows.append({**shape, "cached": target, "block": block, "gpu_j": record["gpu_j"],
                             "seconds": record["seconds"]})
        if next(stream, None) is not None:
            raise ValueError("Records remain after the expected replay")
    return meta, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    manifest_cli = action.add_parser("manifest")
    manifest_cli.add_argument("source", type=Path)
    run = action.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--port", type=int, required=True)
    run.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.action == "manifest":
        print(json.dumps(build_manifest(args.source), indent=2, allow_nan=False))
    else:
        replay(args.manifest, args.output, args.port, args.model)
