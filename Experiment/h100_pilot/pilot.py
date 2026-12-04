#!/usr/bin/env python3
"""Single-GPU metering, archived-shape bridge, and controlled request replay."""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from urllib.request import Request, ProxyHandler, build_opener

OPENER = build_opener(ProxyHandler({}))
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


class Cuda:
    """Identify the CUDA-visible device by PCI address and run a bounded GPU load."""

    def __init__(self):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        self.device = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(self.device), 0)
        count = ctypes.c_int()
        self.call("cuDeviceGetCount", ctypes.byref(count))
        if count.value != 1:
            raise RuntimeError(f"Expected one CUDA-visible device, got {count.value}")
        address = ctypes.create_string_buffer(32)
        self.call("cuDeviceGetPCIBusId", address, len(address), self.device)
        self.address = address.value

    def call(self, name, *args):
        status = getattr(self.driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA status {status}")

    def activate(self):
        self.context = ctypes.c_void_p()
        self.pointer = ctypes.c_uint64()
        self.words = ctypes.c_size_t(2**26)
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(self.context), self.device)
        self.call("cuCtxSetCurrent", self.context)
        self.call("cuMemAlloc_v2", ctypes.byref(self.pointer), ctypes.c_size_t(self.words.value * 4))

    def load(self, seconds):
        deadline = time.monotonic() + seconds
        passes = 0
        while time.monotonic() < deadline:
            for _ in range(128):
                self.call("cuMemsetD32Async", self.pointer, ctypes.c_uint(passes),
                          self.words, ctypes.c_void_p())
            self.call("cuCtxSynchronize")
            passes += 128
        return passes

    def close(self):
        self.call("cuMemFree_v2", self.pointer)
        self.call("cuDevicePrimaryCtxRelease_v2", self.device)


class Meter:
    def __init__(self, cuda, expected="H100"):
        import pynvml as nvml
        self.nvml = nvml
        nvml.nvmlInit()
        self.gpu = nvml.nvmlDeviceGetHandleByPciBusId(cuda.address)
        self.name = self.text(nvml.nvmlDeviceGetName(self.gpu))
        self.driver = self.text(nvml.nvmlSystemGetDriverVersion())
        self.uuid = self.text(nvml.nvmlDeviceGetUUID(self.gpu))
        if expected not in self.name:
            raise RuntimeError(f"Expected {expected}, got {self.name}")
        self.memory_bytes = nvml.nvmlDeviceGetMemoryInfo(self.gpu).total
        try:
            self.power_limit_w = nvml.nvmlDeviceGetEnforcedPowerLimit(self.gpu) / 1000
        except nvml.NVMLError_NotSupported:
            self.power_limit_w = None
        self.node_meter = os.environ.get("PILOT_NODE_METER")
        if self.node_meter and not Path(self.node_meter).is_absolute():
            raise ValueError("PILOT_NODE_METER must be an absolute executable path")

    @staticmethod
    def text(value):
        return value.decode() if isinstance(value, bytes) else value

    def read(self):
        start = time.monotonic_ns()
        gpu_j = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.gpu) / 1000
        node_j = None
        if self.node_meter:
            node_j = float(subprocess.check_output([self.node_meter], text=True, timeout=5).strip())
            if not math.isfinite(node_j) or node_j < 0:
                raise ValueError("The node meter must return finite, nonnegative cumulative joules")
        return {
            "monotonic_ns": start,
            "utc_ns": time.time_ns(),
            "read_latency_ns": time.monotonic_ns() - start,
            "gpu_j": gpu_j,
            "node_j": node_j,
        }


def window(start, end, *, require_positive=True):
    duration = (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
    energy = {unit: None if start[unit] is None else end[unit] - start[unit]
              for unit in ("gpu_j", "node_j")}
    if duration <= 0 or any(value is not None and (value < 0 or (value == 0 and require_positive))
                            for value in energy.values()):
        raise RuntimeError("Invalid duration or an unreadable counter delta")
    return {"start": start, "end": end, "seconds": duration, **energy}


class Recorder:
    def __init__(self, path):
        self.file = path.open("x", encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def write(self, **row):
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        self.file.flush()


def counter_check(cuda, meter, out, seconds, blocks):
    cuda.activate()
    try:
        for block in range(blocks):
            for load in ("idle", "active") if block % 2 == 0 else ("active", "idle"):
                start = meter.read()
                if load == "active":
                    passes = cuda.load(seconds)
                else:
                    time.sleep(seconds)
                    passes = 0
                out.write(kind="telemetry", block=block, load=load, passes=passes,
                          **window(start, meter.read()))
    finally:
        cuda.close()


def completion(port, model, prompt, length, seed, salt=None):
    payload = dict(model=model, prompt=prompt, max_tokens=length, min_tokens=length,
                   ignore_eos=True, temperature=0, seed=seed, stream=True,
                   stream_options={"include_usage": True}, add_special_tokens=False)
    if salt is not None:
        payload["cache_salt"] = salt
    request = Request(f"http://127.0.0.1:{port}/v1/completions",
                      data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    started = time.monotonic()
    first = usage = None
    with OPENER.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if first is None and any(choice.get("text") for choice in chunk.get("choices", [])):
                first = time.monotonic() - started
            if chunk.get("usage"):
                usage = chunk["usage"]
    if first is None or usage is None:
        raise RuntimeError("Expected streamed output and a final native usage record")
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != length:
        raise RuntimeError(f"Request shape changed: {usage}")
    return {"ttft_s": first, "usage": usage}


def token_ids(rng, count, floor=256):
    return [rng.randrange(floor, 50256) for _ in range(count)]


def benchmark(args, meter, out):
    rng = random.Random(args.seed)
    prefix = token_ids(rng, 5440, args.token_id_floor)
    completion(args.port, args.model, token_ids(rng, 1024, args.token_id_floor), 32, args.seed)
    start = meter.read()
    for index in range(32):
        result = completion(args.port, args.model, prefix + token_ids(rng, 2752, args.token_id_floor), 1024, args.seed)
        out.write(kind="bridge_call", index=index, **result)
    out.write(kind="bridge_window", requests=32, **window(start, meter.read()))


def replay(args, meter, out):
    rng = random.Random(args.seed)
    for block in range(args.blocks):
        prompts = {length: token_ids(rng, length, args.token_id_floor) for length in (2048, 8192)}
        conditions = [(prompt, output, cache) for prompt in (2048, 8192)
                      for output in (64, 256, 1024) for cache in ("cold", "warm")]
        rng.shuffle(conditions)
        for index, (prompt_length, output_length, cache) in enumerate(conditions):
            prompt = prompts[prompt_length]
            salt = f"pilot-{args.seed}-{block}-{index}"
            if cache == "warm":
                prime = prompt[:-64] + token_ids(rng, 64, args.token_id_floor)
                completion(args.port, args.model, prime, 1, args.seed, salt)
            start = meter.read()
            result = completion(args.port, args.model, prompt,
                                output_length, args.seed, salt)
            details = result["usage"].get("prompt_tokens_details") or {}
            cached_tokens = details.get("cached_tokens")
            if cache == "warm" and not (cached_tokens is not None and cached_tokens >= .8 * prompt_length):
                raise RuntimeError("Warm replay did not verify at least 80% cached prompt tokens")
            if cache == "cold" and cached_tokens not in (None, 0):
                raise RuntimeError("Cold replay reported reused tokens")
            out.write(kind="replay", block=block, index=index, cache=cache,
                      prompt=prompt_length, output=output_length,
                      **window(start, meter.read()), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("telemetry", "bridge", "replay"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--gpu", default="H100", choices=("V100", "A100", "H100", "H200", "L40S"))
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    # Tekken reserves the first 1000 token IDs for control tokens.
    args.token_id_floor = 1024 if args.model == "mistralai/Devstral-Small-2507" else 256
    if min(args.blocks, args.seconds) < 1:
        parser.error("blocks and seconds must be positive")
    cuda = Cuda()
    meter = Meter(cuda, args.gpu)
    with Recorder(args.output) as out:
        out.write(kind="metadata", phase=args.phase, condition_seed=args.seed,
                  gpu=meter.name, gpu_family=args.gpu, gpu_uuid=meter.uuid, driver=meter.driver,
                  gpu_memory_bytes=meter.memory_bytes, gpu_power_limit_w=meter.power_limit_w,
                  job_id=os.environ.get("SLURM_JOB_ID"), model=args.model,
                  model_revision=os.environ.get("PILOT_MODEL_REVISION"),
                  whole_node_available=bool(meter.node_meter))
        if args.phase == "telemetry":
            counter_check(cuda, meter, out, args.seconds, args.blocks)
        elif args.phase == "bridge":
            benchmark(args, meter, out)
        else:
            replay(args, meter, out)


if __name__ == "__main__":
    main()
