# Data S1 · Data dictionary and provenance

All paths are relative to the package root. CSV files have headers, decimal points and UTF-8 encoding. The package starts with processed usage, grading and meter records. It supports numerical reanalysis, without rerunning paid calls, grading patches or collecting new hardware measurements. Original messages, model responses, patches, operational logs and deployment software are excluded.

## Commercial demand and outcomes

Join files under `data/agents/` by `model`, `suite` and `task` where present. A model is a requested endpoint alias. Providers can change the checkpoint behind an alias.

| File | Observation and fields |
|---|---|
| calls.csv | 1,566 responses. `call` orders calls within attempts. `returned` is the reported alias. Input, generated output and cache reads are token counts. Cache is a subset of input. Blank cache values in 420 rows indicate unavailable counts, treated as zero. Seconds include client and provider delays. |
| attempts.csv | 1,090 matched attempts. `output` sums generated tokens. `accepted` is a binary passing patch or strict proposal match. `outcome_reason` records the terminal result. Status and matched describe record completeness and inclusion. Failed attempts consume tokens. |
| verified_tasks.csv and verified_campaign_dates.csv | Five public issues with repository revisions, environment revisions and image digests. Dates identify the December 2026 campaigns. The SymPy issue represents features and the other four issues represent debugging. |
| grade_recheck.csv | One independent grading record per submitted patch. Passed and required test counts separate regression tests from tests expected to change from failing to passing. The other 19 attempts submitted no patch. |
| lancer_register.csv | 104 manager tasks. Wave identifies the eight initial and 96 additional items. Proposal count, screening length, selection hash and benchmark revision document the sample. The same proposal pool proxies design and review. |
| proposal_scoring_sensitivity.csv | One row per endpoint and proposal task. Primary and explicit scores are binary matches under strict and post hoc scoring. Uniform guess is reciprocal proposal count. [Scoring](analysis/scoring.py) computes Wilson 95% intervals from the recorded outcomes. |

For the original tasks, match `instance_id` to the test split of [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) at revision `c104f840`. The collection used mini-SWE-agent 2.4.2 and SWE-bench 4.1.0. Match proposal task IDs to the Diamond manager split in [OpenAI Preparedness](https://github.com/openai/preparedness/tree/b78dab1da774a6456b1ed9c48c9ff194ee3ff36d). These public identifiers allow retrieval under the original benchmark terms. API generation counts include provider-reported reasoning where available. A reported zero does not establish that no reasoning occurred.

## Serving measurements and transfer

Files under `data/gpu/` use joules (J), watts (W), seconds (s) and milliseconds (ms). Board energy is gross energy during the stated interval. Dividing by 3,600 gives Wh.

- `blocks.csv` and `requests.csv` join on model, revision, stack, family and block. Each of 50 blocks contains 32 serial requests indexed 0–31, with 8,192 input and 1,024 generated tokens. Time to first token (TTFT) is measured in seconds. Block duration less summed TTFT is divided by the remaining generated tokens for post-first latency. Request duration and direct post-first timing are available only for the A40 FP16 control. J per nominal token includes both input and output in the denominator. J per generated token charges prefill as well as generation.
- `additional_qualifications.csv` includes unsuccessful startup configurations. Missing measurements have no imputed energy. `idle.csv` records separate H100 idle windows.
- `calibration_requests.csv` contains 293 original requests across eight H100 issues. Prompt includes cached tokens. `calibration_attempts.csv` gives energy for the enclosing policy windows. These windows overlap and must never be added together.
- `replay.csv` contains 1,156 H100 measurements. Each source request has two replay blocks, each with a cold cache and, if applicable, the observed reuse count. The fit uses nonnegative least squares. Validation withholds each repository in turn. The final simulation uses the full replay fit. The archived comparison uses 326 W divided by 1,642.393366136234 nominal tokens/s.
- `power_1.csv`, `power_64.csv` and corresponding window JSON files support the concurrency sensitivity. Relative time zero is the start of each benchmark wrapper. Integration covers startup and drain, with at most one second of endpoint carry-forward. The concurrency experiment differs from the serial calibration.

## Workload, electricity and emissions

- `data/work/workload_assumptions.csv` gives the paid-time fraction and triangular human hours per item. IC means individual contributor. Review-heavy is illustrative. [Workload conversion](analysis/workload.py) uses 480 paid hours per quarter. Delegation fractions are 0.3, 0.5 and 0.7.
- `data/grid/site_factors.csv` gives 23 balancing authorities, probability weights based on attributed electricity, direct kg CO₂/kWh and separate life-cycle factors in kg CO₂e/kWh. The regional inputs derive from [Guidi et al.](https://doi.org/10.1038/s41893-026-01985-7) and their [central total-output data](https://github.com/gianguidi/hyperscale-emissions/tree/v0.3.1-round3-final), using eGRID2023 Rev. 2. Generation life-cycle factors use IPCC AR5 WGIII Annex III and [Nicholson and Heath](https://www.nrel.gov/docs/fy21osti/80580.pdf).
- `results/simulation/` contains per-engineer quarterly scenarios, annual dedicated H100 cases, task distributions, proxy and retry scenarios, a review-rate sensitivity, conditional regional estimates and phase contributions. The seed is 20261209. Each main scenario uses 100,000 draws. The paired endpoint comparison uses 20,000 draws per profile and counting method. Quantiles track scenario variability. Phase shares of mean emissions differ from shares of variance.
- `data/research_resources.csv` records aggregate allocations, non-overlapping metered windows and usage inventories for the research itself. Earlier and matched campaigns overlap. Do not sum their calls. The research estimate uses observed board kWh × 1.2 × 1.287 for facility kWh, then 429.983 lb CO₂e/MWh × 0.45359237 kg/lb ÷ 1,000 kWh/MWh. Unobserved commercial electricity is excluded. See [facility efficiency](https://sustainable.stanford.edu/projects/sustainable-research-computing/) and EPA eGRID CAMX.
