#!/usr/bin/env python3
"""Measure a matched FP16 generation workload with one CUDA-visible device."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

from pilot import Cuda, Meter, Recorder, token_ids, window
from summarize import summarize

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
SEEDS = (101, 202, 303)
PREFILL_CHUNK = 512
GPU_MEMORY_GB = {"V100": 32, "A100": 80, "H100": 80, "H200": 141, "L40S": 48}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", choices=GPU_MEMORY_GB, required=True)
    args = parser.parse_args()
    if args.snapshot.name != REVISION or not (args.snapshot / "config.json").is_file():
        raise ValueError("Missing frozen 7B checkpoint")

    import torch
    from transformers import AutoModelForCausalLM, DynamicCache

    meter = Meter(Cuda(), args.gpu)
    if meter.memory_bytes < (GPU_MEMORY_GB[args.gpu] - 4) * 2**30:
        raise ValueError(f"Expected the {GPU_MEMORY_GB[args.gpu]} GB {args.gpu} variant")
    x = torch.ones((16, 16), device="cuda", dtype=torch.float16)
    if float((x @ x)[0, 0]) != 16:
        raise ArithmeticError("FP16 CUDA smoke test failed")
    runtime = {"gpu": meter.name, "device_capability": torch.cuda.get_device_capability(),
               "torch": version("torch"), "cuda": torch.version.cuda, "transformers": version("transformers"),
               "attention_backend": "eager", "dtype": "float16", "checkpoint": MODEL,
               "prefix_caching": False, "prefill_chunk": PREFILL_CHUNK, "max_num_seqs": 1}
    (args.out / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager", device_map={"": "cuda:0"},
    ).eval()

    @torch.inference_mode()
    def completion(prompt, count):
        started = time.monotonic()
        cache = DynamicCache()
        data = torch.tensor([prompt], device="cuda", dtype=torch.long)
        for chunk in data.split(PREFILL_CHUNK, dim=1):
            last = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = last.past_key_values
        next_token = last.logits.argmax(dim=-1)
        torch.cuda.synchronize()
        ttft = time.monotonic() - started
        for _ in range(1, count):
            last = model(input_ids=next_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = last.past_key_values
            next_token = last.logits.argmax(dim=-1)
        torch.cuda.synchronize()
        return {"ttft_s": ttft, "usage": {"prompt_tokens": len(prompt), "completion_tokens": count,
                "total_tokens": len(prompt) + count, "prompt_tokens_details": {"cached_tokens": 0}}}

    for seed in SEEDS:
        path = args.out / f"bridge-{seed}.jsonl"
        rng = random.Random(seed)
        prefix = token_ids(rng, 5440)
        completion(token_ids(rng, 1024), 32)
        with Recorder(path) as out:
            out.write(kind="metadata", phase="bridge", condition_seed=seed, gpu=meter.name,
                      gpu_family=args.gpu, gpu_uuid=meter.uuid, driver=meter.driver,
                      gpu_memory_bytes=meter.memory_bytes, gpu_power_limit_w=meter.power_limit_w,
                      job_id=os.environ["SLURM_JOB_ID"], model=MODEL, model_revision=REVISION,
                      whole_node_available=False)
            start = meter.read()
            for index in range(32):
                result = completion(prefix + token_ids(rng, 2752), 1024)
                out.write(kind="bridge_call", index=index, **result)
            out.write(kind="bridge_window", requests=32, **window(start, meter.read()))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        report = summarize(records)
        (args.out / f"bridge-{seed}-summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
