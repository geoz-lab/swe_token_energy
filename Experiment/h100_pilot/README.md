# H100 pilot for electricity per accepted software task

**Primary question.** Does a conversion that distinguishes fresh input, reused input, and generated tokens reduce electricity prediction error on unseen repositories? How much electricity does the pinned agent policy use per successful execution when its failures are counted?

The study uses one H100 SXM5, one BF16 Qwen3-Coder-30B-A3B-Instruct checkpoint and vLLM 0.23.0. [The version file](versions.env) pins the model commit and the official Linux amd64 container digest. The repository-task arm uses mini-SWE-agent 2.4.2, a single serial request stream and the release's SWE-bench prompt. The bridge reproduces the archived **request shape**. Its model snapshot and runtime are recorded as part of this new pilot.

## 1. Check measurements and serving

| Stage | Work and measurements | Gate |
|---|---|---|
| GPU telemetry | Five paired one-minute idle and active CUDA memory-workload windows, with order alternating. Record NVML cumulative energy, both timestamps, meter-read latency, GPU UUID and driver. | Complete all ten windows, with active power above its paired idle in all five blocks and median active GPU power at least 10% greater than median idle. |
| Archived-shape bridge | After a warm-up, send 32 serial requests with 8,192 input IDs, 1,024 generated IDs and a common 5,440-token prefix. Measure GPU energy and tokens over the same window and record median TTFT. | All 32 requests have the specified lengths and native usage. Report J per nominal token and TTFT alongside the archived 0.198 J/token and 0.105 s. Investigate a J/token discrepancy above 25% and retain the recorded result. |
| Controlled replay | Randomize 12 conditions per block for three blocks. Cross 2,048 and 8,192 input tokens, 64, 256 and 1,024 output tokens, and cold and warm prefix cache. Use a unique salt for each condition and exclude the warm-cache priming call from its measurement window. | All 36 windows have native usage and valid energy. Warm requests verify at least 80% reused input. Cold requests have no priming, a unique salt and zero reported reuse when available. |

[The NVML cumulative counter](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) reads GPU energy. To claim node-input electricity, obtain an exclusive allocation and access to a calibrated node-input meter or approved metered PDU channel mapped to this node. Set `PILOT_NODE_METER` to an absolute, approved executable that returns cumulative joules as a single number with a fresh reading. Record instrument identity, mapping, cadence and resolution. Validate the meter with paired windows and bracket model and task stages with warmed-idle measurements at unchanged runtime settings. Report raw and matched-idle-adjusted energy separately. Retain read delays and explain any material timing uncertainty. GPU and node input are nested boundaries. Adding the readings would double-count the GPU.

## 2. Lock tasks and execution

[The manifest](tasks.csv) fixes 32 public SWE-bench Verified tasks at dataset revision [c104f840cc67f8b6eec6f759ebc8b2693d585d4a](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a). This is a purposive maintenance cohort. Difficulty labels come from the dataset. Public benchmark exposure limits conclusions about novel tasks. [SWE-bench Verified audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)

- **Calibration (eight issues).** Two issues each from Astropy, pytest, Pylint and scikit-learn.
- **Evaluation (24 issues).** Six each from Django, Matplotlib, SymPy and Sphinx.
- **Randomization.** Generate the registered order with `python analyze_attempts.py > attempt-order.csv`. Run seeds 101 and 202 in separate randomized orders in each split. Complete and inspect calibration first. Freeze the model, image digest, harness, budgets, exclusions and fitted specifications before the evaluation.
- **Policy.** One execution per issue and seed, 60 model calls, 1,024 generated tokens per call, 60 seconds per tool command, 20 minutes before the harness stops scheduling new actions, temperature 0.2 and automatic prefix caching scoped to the attempt. Record the last in-flight action and actual stop time. The initial cache is cold for each execution. Record aborts, timeouts and empty submissions.
- **Execution environment.** Each manifest row pins its official benchmark OCI image digest. Preserve the staged SIF checksum. Use a fresh writable job-local sandbox at the registered base, with no network, home, host-filesystem or site bind paths visible to the model's commands. Run the isolation and base check on one calibration image before starting the cohort. Provide the adapter only the visible issue JSON keys `instance_id`, `base_commit`, and `problem_statement` extracted from the pinned dataset. Keep reference and grading patches outside the task sandbox and prompt.
- **Grading.** For each task, verify in the official [SWE-bench evaluation harness](https://github.com/SWE-bench/SWE-bench) that the clean base fails at least one required fail-to-pass test and that the reference patch passes every required fail-to-pass and pass-to-pass test. Grade submissions on a fresh base using the same assertions, image and time budget. Keep the grader external to the agent. Lock its version and image digests with the study manifest. Record those versions in the ledger before releasing aggregate results. Reject unappliable patches or patches modifying grading assets. Record infrastructure failures separately and repeat that assignment after correcting the cause. Preserve the original run ID and failure in the run log.

## 3. Compare predictions and report acceptance

The request-window target sums gross joules measured around serial model calls. The policy-window target covers agent execution including tool and test time, retries and timeouts. Record both with tool timestamps and native call usage. Keep GPU-only and node-input results separate. Model loading and building task sandboxes precede the measured policy.

- **Reference.** Use 0.1985 GPU J per nominal input-plus-output token. The node comparison uses the original 1.2 host multiplier as a separate baseline assumption.
- **Fitted alternatives.** Fit fresh input, reused input and generation on calibration tasks. The context model adds call count and a generation-by-context term. Use controlled replay to check coefficient interpretation and coverage. The evaluation script fits by least squares with predictions bounded below by zero. It skips rank-deficient specifications and reports its complete-case coverage. A failed request with missing usage can still contribute to measured policy energy.
- **Prediction gate.** Require complete records for at least 12 calibration and 40 evaluation executions spanning at least 20 held-out issues. Report Wh MAE, signed aggregate prediction bias, and task-clustered bootstrap intervals. A replacement must reduce MAE by at least 20%, have absolute signed bias at most 15%, and show a positive lower bound for the paired 95% interval of the MAE gain. Inspect context and cache strata and leave one repository out as a sensitivity check before publication. Use the simpler valid model when it meets the same decision rule and performs similarly.
- **Outcome gate.** Report acceptance and unique issues covered. Compute Wh per success as total policy energy from all assignments divided by successful task–seed executions. Report it as a pilot estimate with an interval when at least 12 successes span at least eight issues and all 48 evaluation executions have valid energy at that boundary. Keep zero acceptances and missing measurements visible. The sample is for feasibility and effect-size estimation.
- **Evidence priority.** If model prediction error concentrates in cache or context, collect more examples in that stratum. If the meter and conversion are adequate, the next study can compare a single intervention at comparable acceptance and latency. The work-item diary and U.S. grid attribution remain separate from the hardware pilot.

## Sherlock commands

Run from this directory on Sherlock after checking available features and local instructions. The example uses the existing Conda interpreters, public partitions and scratch for reconstructible assets and run outputs.

```bash
export PILOT_VLLM_WRAPPER="/absolute/path/to/Experiment/exp2_token_gen/vllm_apptainer.sh"
telemetry=$(sbatch --parsable -p gpu -G 1 -C GPU_SKU:H100_SXM5 sherlock.sbatch telemetry)
assets=$(sbatch --parsable -p normal prepare.sbatch)
sbatch --parsable -p gpu -G 1 -C GPU_SKU:H100_SXM5 --time=01:00:00 \
  --dependency="afterok:$telemetry:$assets" sherlock.sbatch model-smoke
```

Stage one calibration image and its visible metadata on the CPU partition. Its job writes the SIF checksum and OCI receipt. Then use that image for the first real-task execution. Review the isolation and grading preflight before scheduling the rest of the cohort.

```bash
issue=astropy__astropy-13033
task_job=$(sbatch --parsable -p normal prepare_task.sbatch "$issue")
task_assets="$SCRATCH/token_experiment/pilot-assets/task-images/$issue/$task_job"
sbatch --parsable -p gpu -G 1 -C GPU_SKU:H100_SXM5 --time=01:00:00 \
  --dependency="afterok:$task_job" sherlock.sbatch attempt "$issue:101" \
  "$task_assets/visible-issue.json" "$task_assets/task.sif"
```

Job outputs are in `$SCRATCH/token_experiment/runs/<job-id>`. Keep durable copies of approved research outputs outside scratch. The repository stores protocol, code and approved aggregates. The run directory stores traces and patches. Record completed jobs and artifact hashes in the study ledger.

For the single-H100 bridge and replay, run the following check against the archived serving cells from the manuscript analysis bundle. Use the completed attempt directory when Slurm has requeued the job. The check reconciles the raw GPU counters and native token counts, verifies all 36 replay windows, and reports the cold–warm and decode-length differences within each block.

```bash
python validate_serving_run.py /absolute/path/to/completed-attempt \
  /absolute/path/to/local_serving_cells.csv --job-id JOB_ID
```

## Refreshing results

### Trace-shaped H100 calibration

`trace_replay.py manifest` builds the design from the metered requests in the
eight registered calibration issues. The manifest contains public issue IDs,
repository groups, and observed prompt, reused-prefix, and generation counts.
Use `sherlock.sbatch trace-replay` with its absolute path and the pinned Qwen3-Coder
profile. Each of two randomized blocks runs every shape cold. For the shapes
that originally reused a prefix, the block also verifies the exact reused-prefix
length in a separate measured request. Priming occurs outside the request meter
window. Synthetic token IDs and forced output lengths give a controlled shape
replay.

```bash
python trace_replay.py manifest /absolute/path/to/calibration/meter > trace-manifest.json
uv run fit_trace_replay.py /absolute/path/to/completed-replay /absolute/path/to/calibration/meter
```

The fit compares a nominal-token scalar, a fresh/reused/generated-token model,
and a model with an intercept and a decode-by-context term. The archived scalar
is a fixed reference. Each calibration fold excludes exactly one source
repository and all of its replay variants. After reviewing the calibration,
freeze the saved full-replay coefficients and use them to predict GPU request
energy in the disjoint repository cohort.

### Original task-level fitting protocol

After grading, merge one `attempt.jsonl` row per registered assignment with the external outcome (`accepted`, `rejected`, `empty_patch`, `agent_timeout`, or `budget_stop`) and retain the raw logs separately. Use the `token-energy-exp2` interpreter with NumPy to run:

```bash
python analyze_attempts.py /absolute/path/to/graded-attempts.jsonl > summary.json
```

The summary includes input and manifest checksums, counts, error summaries and the outcome gates. When new evidence passes those gates, archive the summary and use the same input version to update the paper's results, held-out prediction figure, sensitivity transfer cases and claims, Overleaf package, and GitHub aggregate notes. Revisit the AGU poster only where it uses a changed input or conclusion. A serving smoke run verifies instrumentation and has no patch outcomes. It cannot update the software-task estimates.

## Matched cross-device serving experiments

The main H100 task pilot remains the acceptance study. The cross-device jobs use controlled completions and compare GPU energy and latency. Each job runs three archived-shape bridge blocks of 32 requests with matched seeds, then the same 36-window context/output/cache design. Each block records same-window GPU joules and native tokens. The aggregate reports all three J/token values, median and p95 TTFT, and replay energy by condition. Repeating on separate allocations is required to characterize device-to-device variation. The first comparisons use within-allocation blocks.

| Group | Checkpoint and runtime | Sherlock GPUs |
|---|---|---|
| Larger model | Registered 30B Qwen checkpoint, BF16, single GPU, pinned vLLM | A100 SXM4 80 GB, H100 SXM5 80 GB, H200 SXM5 141 GB |
| Smaller model | Registered 7B Qwen checkpoint, BF16, same vLLM and request design | H100 SXM5 80 GB, L40S 48 GB |
| Volta readiness | Same GPU-counter workload used for H100 telemetry | V100 SXM2 32 GB |

Configure the serving runs with `PILOT_PROFILE=large` or `small` and `PILOT_GPU` matching the Slurm constraint. Select the appropriate partition and use explicit job time. The A100 and H200 owner-partition jobs use requeue and retain another run directory on restart. For V100 model serving, qualify a separate FP16 workload using a CUDA 12 runtime explicitly supporting compute capability 7.0. Repeat that exact software and model configuration on an H100 (and on an A100 where available) to anchor the legacy comparison. [Sherlock hardware](https://www.sherlock.stanford.edu/docs/tech/) · [vLLM GPU requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) · [NVIDIA CUDA architecture support](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

Group completed run directories by checkpoint and runtime before summarizing:

```bash
python compare_devices.py /absolute/path/to/completed/run-1 /absolute/path/to/completed/run-2
```

Within each replay block and input length, all measured cells use the same prompt
token IDs. Cache salts isolate cells. The summary checks native token counts and
cache-hit evidence. It reports cold-minus-warm GPU joules and the incremental
GPU joules per generated token between adjacent output lengths as paired block
contrasts. Save all block values when reporting these operating-point estimates.

Use concurrency one to compare interactive service. A later throughput test should replay identical arrival schedules at a prespecified p95 TTFT limit, alongside a separate saturation sweep. Record service latency, throughput and GPU energy together. A measured result for one checkpoint, device or runtime enters the manuscript only under its measured conditions.

### Candidate checkpoints for broader model coverage

- **GPT-OSS-20B** at `6cee5e81ee83917806bbde320786a8fb61efebee` adds a second mixture-of-experts family with native MXFP4 weights. The indexed weights total 12.82 GiB. Archived runs covered A100, H100, and H200. Qualify the A100 backend with the pinned vLLM runtime before measuring the new matrix. [Checkpoint](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Serving guide](https://developers.openai.com/cookbook/articles/gpt-oss/run-vllm)
- **Devstral Small 24B** at `bd165ab26cebbcc2eea2c4ecbfc07f3ac42b3c39` adds a dense BF16 coding model. The indexed weights total 43.91 GiB. Stage one checkpoint format and use the native Mistral tokenizer for the smoke test. Validate single-GPU serving at the same 16,384-token context limit. [Checkpoint and launch settings](https://huggingface.co/mistralai/Devstral-Small-2507/tree/bd165ab26cebbcc2eea2c4ecbfc07f3ac42b3c39)

For each model, hold the revision, weight precision, runtime, and request conditions fixed across GPUs. Record the selected backend on each allocation. Match the token shapes for the controlled replay. For a common set of public software-task prompts, record each tokenizer’s realized input length and generated length separately.

The `gpt-oss` and `devstral` profiles stage the pinned checkpoint with `prepare.sbatch`. The Devstral profile uses the official consolidated BF16 weights and native Tekken tokenizer. The GPT-OSS profile loads the weights from the published MXFP4 index. Run `sherlock.sbatch model-smoke` on one A100 80 GB after the corresponding asset receipt is ready. Use the 32-request bridge and 36-window replay to qualify fixed token lengths, prefix reuse, and cumulative GPU energy. This is a serving check for synthetic requests.

```bash
python validate_serving_run.py /absolute/path/to/completed-smoke --job-id JOB_ID \
  --gpu A100 --model MODEL_ID --revision PINNED_COMMIT
```

## Two-issue H100 coding pilot

Run the pinned Qwen3-Coder-30B-A3B-Instruct, GPT-OSS-20B and Devstral Small 1.1 checkpoints on one H100 SXM5 80 GB. Each model attempts `pytest-dev__pytest-7521` and `pytest-dev__pytest-7571` once at seed 101. The fixed model order is Devstral, Qwen, then GPT-OSS. Qwen receives the two issues in reverse order. This is a calibration sample from one repository.

For each issue, export `git archive --format=tar.gz` at the manifest's registered base from its official digest-pinned image. Stage this as `source.tar.gz` with `task.json` produced by `extract_task.py` and a `receipt.json` containing `instance_id`, `base_commit`, `task_image`, and `archive_sha256`. Keep reference and grader patches out of these bundles. In offline Docker, run `grade_docker.py` without a candidate to check the clean and reference patches before launch.

Run `coding_pilot.sbatch` from the pilot directory with the source bundle root. Request one H100 80 GB and supply the staged vLLM assets and wrapper. The 40-call follow-up starts a fresh server per model and verifies two live actions before that model's attempts. A common JSON schema constrains the same file actions for all checkpoints. GPT-OSS uses a Harmony final-channel prompt through raw completions, and Qwen and Devstral use chat completions. Each attempt has a fresh cache salt, 1536 generated tokens per call, and 360 seconds to schedule calls. The prompt keeps the latest four action-result pairs and lists edited files. Long reads are clipped and the harness preserves nonempty diffs at cutoff. The GPU counter covers the issue attempt including file-tool time. Model loading, format checks, task preparation, and grading occur outside the attempt windows.

Copy `baseline-ISSUE/summary.json` and each completed model phase into one local archive with `PROFILE/ISSUE` subdirectories. Grade each candidate on a fresh base with `grade_docker.py --patch` and put its output in that attempt's `grade/` directory. Acceptance requires passing all registered repair and regression tests. Run `python summarize_coding_pilot.py ARCHIVE --job-id JOB_ID --call-budget 40` to reconcile native token use, GPU energy, tool preflights, and grades. The validator's default 16-call mode reproduces the earlier pilot. Sum GPU energy for both attempts and divide by accepted patches. With zero acceptances the ratio is undefined.

## Commercial endpoint token screen

[The assignment script](commercial_plan.py) fixes three public maintenance issues across the short, medium, and long effort strata, nine endpoints, and two repetitions per issue and endpoint. It also lists a possible six-issue follow-up. Use `python commercial_plan.py --assignments` to record issue, image, endpoint, repeat, and per-attempt price assumptions before launch. Check model availability and rates in the study project before each stage. The screen uses GPT-5.6 Sol and Terra, Claude Fable 5.2, Opus 5.5 and Sonnet 5.5, and Gemini 4 Carbon, Argon, Neon and Hydrogen. [OpenAI model pricing](https://developers.openai.com/api/docs/models) · [Claude model pricing](https://platform.claude.com/docs/en/about-claude/pricing) · [Gemini model pricing](https://aistudio.google.com/docs/pricing)

Apply the same pinned mini-SWE-agent text prompts and isolated benchmark image for all providers. Request each endpoint’s medium reasoning setting. Allow 40 generation calls, up to 20 minutes before the next action stops scheduling, 250,000 cumulative input tokens and 24,000 cumulative generated tokens per attempt. Cap each call at 32,000 input and 4,096 generated tokens. Use the native input-count endpoint to reserve budget before generation and stop after a response that exceeds the reservation or fails validation. Model-specific reasoning and caching policies are part of the measured endpoint configuration.

One CPU Slurm job runs the registered repetitions for one provider and one staged issue. The job verifies the visible metadata and image receipt and starts each attempt from a fresh sandbox. Credentials come from the user's existing file and remain outside the sandbox and run records. A reserved assignment slot prevents automatic paid reruns.

```bash
sbatch --parsable -p normal commercial_screen.sbatch \
  /absolute/path/to/staged-issue /absolute/path/to/credentials.env Gemini
```

Use Docker for a commercial-only run when an offline Apptainer namespace is unavailable. Stage the registered `linux/amd64` image by digest in advance. The adapter starts a fresh network-disabled container, drops capabilities, mounts no host paths, and checks out the clean registered revision before generation. The benchmark image may open at an environment setup revision. Use the same container configuration for all attempts in a comparison and record the platform in the run ledger.

```bash
python commercial_agent.py --local-docker --model gpt-5.6-sol --repeat 1 \
  --task /absolute/path/to/visible-issue.json \
  --credentials-env /absolute/path/to/credentials.env \
  --output /absolute/path/to/new-run-directory
```

For the pinned Verified archive, use `swebench==4.1.0` for grading. Run the clean baseline and reference-patch checks before grading a candidate. Keep these files and logs outside the agent sandbox. Use the same registered image and base for validation and candidate grading.

```bash
python grade_docker.py pytest-dev__pytest-7521 /absolute/path/to/pinned-verified.parquet \
  /absolute/path/to/new-validation-directory
python grade_docker.py pytest-dev__pytest-7521 /absolute/path/to/pinned-verified.parquet \
  /absolute/path/to/new-grading-directory --patch /absolute/path/to/prediction.patch
```

Each completed attempt must reconcile logged call counts and native input and output totals. Keep cache read, cache write, and reasoning fields at their provider-defined meanings and mark missing components. Summarize matched issue-level contrasts across the two repetitions and report coverage, budget stops, timeouts, and failures. Grade submitted patches independently as described above. Record native usage even when an attempt produces no accepted patch. The commercial endpoints provide token and timing data. The separate GPU jobs measure electricity on Sherlock.

### Coding-task comparison for Figure 2 and Table 1

The `modern_screen` assignments use pytest issues 7521 and 7571 and two
attempts per endpoint and issue. `function_repair.py` adds HumanEvalFix
Python/0 and Python/1 from the pinned dataset. For the additional cases,
`modern_expansion` registers Astropy 13033 and scikit-learn 10844 for one
attempt each. Use the corresponding additional function tasks Python/2 and
Python/3 once each. The policy and all 14 endpoint configurations are shared
across cases. Provider-specific medium reasoning and tokenization remain part
of each configuration. Decimal rates in `commercial_plan.py` are budget
estimates per million tokens. The OpenAI input estimates include headroom
for short prompt-cache writes.

Use separate run roots for the two repetitions and the additional cases. For each configured `$model`
and pytest `$issue`, keep the attempt under the corresponding `$run` and
retain the independent grade in its `grade` subdirectory. Store both function
attempts for the same repetition in that run root. Redirect the execution log
for an incomplete attempt to a `.log` sibling with the same stem.

```bash
python commercial_agent.py --local-docker --model "$model" \
  --stage "$stage" --repeat "$repeat" --bounded-history --task "$visible_task" \
  --credentials-env "$credentials" --output "$run/$model-$issue"
python grade_docker.py "$issue" "$verified_parquet" "$run/$model-$issue/grade" \
  --patch "$run/$model-$issue/prediction.patch"
python function_repair.py "$humaneval_parquet" Python/0 "$model" \
  "$credentials" "$run/$model-humaneval-0"
python validate_modern_screen.py "$first_run" --repeat-run "$second_run" --expansion-run "$additional_run" \
  --table modern_token_rows.tex --csv modern_token_attempts.csv
```

Run the independent repository grader for each submitted patch. Keep test
results for HumanEvalFix repairs and retain no-patch and policy-stop attempts
in the comparison when their native usage is complete. The validator reports
data gaps separately so observed acceptance has a visible denominator.

## Eight-issue H100 qualification

Use the eight `calibration` assignments in `tasks.csv` once at seed 101.
The server uses the pinned BF16 Qwen3-Coder-30B-A3B checkpoint and vLLM 0.23.0,
with a unique prefix-cache salt per attempt. The mini-SWE-agent 2.4.2 policy
keeps the system prompt, issue and recent turns within a 24,000-character
history budget. It can edit and test in a network-disabled Linux AMD64 Docker
container. The container begins at the verified base tree with fresh local Git
history. A native submission or the tracked working-tree diff at a budget stop
can enter the independent SWE-bench 4.1.0 grader.

The Slurm `calibration` phase starts a loopback-only meter inside the GPU
allocation. The local client `calibration_client.py --ssh-node NODE` sends
each request over an attended SSH standard-input/output channel through
the login node to the assigned GPU node. The deployment requires a private
per-run session token on both ends. Keep that token outside the repository and
pass the paths as arguments.
The meter records every request's native usage and GPU-counter window, plus a
gross board-energy window from beginning to end of the attempt. Local CPU,
Docker setup, independent grading, and model initialization are outside that
window. Keep the clean-base and reference preflights, candidate grades, and
meter records together. Run `validate_calibration.py --help` to check the
complete cohort before reporting a qualification outcome.

## Matched contemporary token screen

The `modern_screen` assignments use two public SWE-bench Verified issues.
The HumanEvalFix extension uses the Python/0 and Python/1 function repairs
from the pinned HumanEvalPack release. Use `commercial_agent.py --stage
modern_screen --bounded-history` for the repository tasks and
`function_repair.py` for the function tasks. Both use the same 40-call
policy with 250,000 native input tokens, 24,000 native generated tokens and
24,000 characters of recent history. The function fixtures include the
buggy function and docstring. The clean base and reference are checked
against the published tests before a fresh container grades the submission.
The screen measures endpoint-native counts and patch grades. Use
`validate_modern_screen.py` to rerun the pairing and accounting checks.

### Expanded generation-call depth

Use `repeat_panel.py` with the pinned HumanEvalPack Python parquet,
SWE-bench Verified data, the visible task JSONs, the archived attempt CSV,
the provider credentials file, and a new output directory. The plan starts
with one four-task wave per endpoint and suite, then repeats balanced waves
to meet 50 additional verified generation responses per endpoint and
cumulative floors of 101 for HumanEvalFix and 31 for SWE-bench Verified.
Use `summarize_call_depth.py` to reproduce the combined attempt CSV, summary
JSON, and LaTeX table from the Analysis ZIP. The summary distinguishes
complete attempts with verified grades from the recorded provider responses in
incomplete attempts. It also gives the fixed wave separately from subsequent
repetitions. The December 3 study added 1,580 verified calls across 221 complete
attempts, and all 14 endpoint configurations reached the three floors.

### Expanded matched task panel

The breadth experiment assigns one run to every combination of the 14
registered endpoints and 36 distinct tasks. It includes 24 HumanEvalFix
repairs and 12 SWE-bench Verified issues across seven repositories. The
earlier eight tasks remain in the panel. Previously reserved held-out
energy-validation issues retain their original assignments.

Use the pinned Python and Verified parquet snapshots and the digest-pinned
evaluation images in `tasks.csv`. New repository images must pass the offline
base and reference checks with `grade_docker.py` before API dispatch. For a
new output directory, run `breadth_panel.py` with the two parquet paths, the
local credentials file, and the output path. `--freeze-only` writes the task
and endpoint registry without calling providers. The runner saves all terminal
assignments, complete usage, and incomplete receipts. `summarize_breadth.py`
recomputes the usage and grade checks and regenerates Table 1.
The function harness starts reference checks with bytecode writes disabled.
The archive identifies repeat setup for cases that stopped before provider
dispatch. `recover_breadth.py` reconciles terminal agent and usage records
after an interrupted Docker cleanup. It grades saved patches offline.

### Matched FP16 serving bridge

Use `volta_bridge.sbatch` from a directory containing `fp16_bridge.py`,
`pilot.py`, and `summarize.py`. The Volta bridge uses the group's
installed CUDA-enabled `qwen` environment and pinned Qwen2.5-Coder-7B-Instruct
weights. It checks FP16 execution on the allocated device. The V100 32 GB
and H100 control use FP16 Transformers 4.52.3, eager attention, and 512-token
prefill chunks. A fresh KV cache is started for each request. Each device
runs three serial 32-request blocks with 8,192 input and 1,024 generated
tokens. The work records NVML energy and first generated-token latency for
each block. Report this as a separate configuration from the BF16 vLLM panel.

The original jobs, 54525690 and 54525691, used vLLM 0.8.5.post1. The installed
XFormers package had no CUDA kernels, so the FP16 Transformers jobs replaced
that configuration. The new V100 job is 54526700 and the H100 control is
54526701. Use `validate_volta_bridge.py` against the two output directories
after the runs complete to reconcile counter windows, token shapes, and
software. The same script and protocol also run on A100 SXM4 80 GB, H200
SXM5 141 GB, and L40S 48 GB. Use one device per allocation, the recorded
hardware constraint, and the identical pinned software and model snapshot.
Retain the allocation logs for the resource ledger.
