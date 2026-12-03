# Date-screened public software work items

The evaluation panel contains `gpt-6.2-sol`, `claude-fable-5-2`, and
`gemini-4-neon`. Each was reachable on the study account. Their public
announcement dates were November 17, November 9, and November 18, 2026,
respectively. We used November 19 at 00:00 UTC as the common boundary.
We checked the dates of available task-defining artifacts and their links
to the final work items. The timestamps are a public exposure check.

The sample is purposive. It requires both reliable task provenance and a
frozen grading check. Patch tasks reproduce a defined portion of an actual
repository change. Design tasks reconstruct a decision prompt from public
planning material. Review tasks focus on selected hunks and include some
context from the reviewed revision. A rubric distinguishes the required
finding or design constraints. It can accept an alternative design that
meets them. Reviewed findings were historically reported by either a human
or a bot. The case records identify the origin.

## Execution and evaluation

- Patch tasks use mini-SWE-agent 2.4.2 with a single fenced shell action,
  medium reasoning, and 24,000 retained context characters. The common
  limits are 25 calls, 480 seconds, 140,000 cumulative input tokens, and
  16,000 cumulative generated tokens. Each call allows up to 32,000 input
  and 4,096 generated tokens. Input preflight and provider-specific
  framing reserves can stop requests earlier.
- Offline baseline checks apply the upstream tests to the pre-merge tree.
  They require a task-specific failure or the exact absence of a requested
  implementation, followed by a pass with the upstream implementation
  applied. Candidate grading starts again from the original tree and
  requires the frozen upstream test subset and source-path scope.
- Architecture and review use one response at medium reasoning and at
  most 8,192 generated tokens. A preflight limits input to 16,000 tokens
  including a reserve. The 4,096-token feasibility run is archived
  separately. Written attempts were retried once after a transport
  failure returned no usable response. Their initial incomplete receipts
  are retained. A scoring pass with model labels hidden checked each
  nonempty submission against all rubric criteria. One AI assessor did
  the scoring. No other evaluator independently checked that pass.
- The archive records returned IDs, native usage, final outcomes, reasons,
  and case and submission hashes. Generated tokens include reported
  reasoning and visible answer tokens. Native input includes reported
  reused and written cache entries. A limit or action-format failure with
  complete usage counts as a complete policy outcome. Provider or grader
  errors without a complete record remain incomplete. Token quantities
  in incomplete rows describe the known counts only.
- The same case is attempted by all three endpoints. Every case with three
  complete results enters the empirical mixture. The analysis resamples
  these joint input, generated, and acceptance tuples. Repository-cluster
  resampling gives an exploratory interval around the sample median.
  This sample supports a conditional scenario under the study policies.
  PR review and design have shorter trajectories by construction. The
  data do not identify a production-scale tail.

## Reproduction

Run the archive validator from the manuscript root.

```sh
python3 analysis/dated_work_item_distribution.py \
  h100-pilot/results/dated-work-items-2026-12-02 attempts.csv distribution.json
```

The freeze files pin fixtures dispatched in each wave. The archive holds
the frozen prompts, baseline receipts, rubrics, grading receipts, native
usage, and reproducible analysis. To rerun a patch case, retrieve the
pinned base commit as a source tarball from the repository's codeload
endpoint and check its SHA-256 against the freeze. Supply a Linux
Python 3.12 wheelhouse matching the case dependencies. The pinned Docker
image is defined in `function_repair.py` and executes with no network.
Use `run.py --help` for offline baseline and API dispatch arguments.
Supply provider credentials locally through `--credentials`. An API
rerun can use a different endpoint revision and produce a different answer.

## Native shell rerun

The rerun uses `--native-tools` with the same eleven coding cases, Docker
fixtures, grader, reasoning setting, and run limits. The native policy is
`native-shell-v2`. It provides a declared `run_shell` function on each
endpoint. It returns associated function results and retains signed model
metadata during an active exchange. It bounds shell output to 8,000
characters and restarts the exchange from a compact plain-text transcript
when the visible history cap is exceeded. The final smoke tests verified
shell feedback, compaction, and a correct patch submission on all three
endpoints. The archived development receipts include the initial
transport and history-compaction failures, which contribute only to
resource accounting.

Refusals end a run. An unusable provider response retains partial usage and
is marked incomplete. Each accepted patch is graded again in a clean
container. The ordered first and second runs support a pairwise descriptive
comparison. The interface, instructions, and history representation change
together. Monte Carlo draws use a single named policy and preserve the
observed input, generated, and acceptance tuple.
