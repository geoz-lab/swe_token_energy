# Data S1 · From Tokens to Carbon

**Electricity and Emissions Accounting for Agentic Software Engineering Workloads**

Ge Zhang, Jingru Cheng, Zitong Huang, Zhibo Dai, Huiyuan Chen and Anthony R. Kovscek

Manuscript companion, 17 December 2026 · [Source repository](https://github.com/geoz-lab/swe_token_energy/tree/main/energies)

This package connects commercial token counts to a measured open-weight serving proxy. It also estimates the electricity of a reserved accelerator. Keep the two accounting boundaries separate. Neither measures electricity drawn by a commercial provider.

## Run the analysis

Extract Data S1 or open the repository’s `energies` directory. Use Python 3.12 in a fresh environment. Installation needs a package index or local wheels. The analysis runs offline on a CPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output rebuilt
```

The final command checks SHA-256 hashes, reconciles calls and meter blocks, refits the models, runs the simulations and creates five vector figures. It checks CSV and JSON values against [results](results/) with relative tolerance 1e-8 and absolute tolerance 1e-9. Table text must match exactly. PDF checks verify the file format since rendering can vary across systems. Omit `--output rebuilt` to run in temporary storage. Use a new output directory on each run.

## Find a result

| Manuscript | Inputs and method | Reproduced output |
|---|---|---|
| Figure 1 and workload appendix | Time shares and triangular durations in [work](data/work/) | [Quarterly rates](results/work/quarterly_rates.csv) |
| Figure 2, Table 1 and scoring appendix | [Calls, attempts and grade records](data/agents/) | [Endpoint scores and intervals](results/agents/endpoint_scoring.csv) |
| Figure 3 and Table 2 | [Fixed-shape measurements](data/gpu/) | [Configuration statistics](results/gpu/configuration_summary.csv) |
| H100 calibration appendix | [Repository-grouped regression](analysis/calibration.py) | [Issue errors](results/gpu/h100_transfer_models.csv) and [coefficients](results/gpu/h100_trace_fit.json) |
| Figures 4–5 and Tables 3–5 | [Quarterly and annual simulation](analysis/simulate.py), [sensitivity scenarios](analysis/review_scenarios.py) | [Scenarios](results/simulation/scenarios.csv), [endpoint comparison](results/simulation/endpoint_sensitivity.csv) and [variance shares](results/simulation/emissions_variance.csv) |
| Research footprint | [Aggregate resource ledger](data/research_resources.csv) | [Arithmetic checks](analysis/check_inputs.py) |

The [figure script](analysis/figures.py) and [style settings](analysis/style.json) produce [five PDFs](results/figures/). The [table directory](results/tables/) contains the numerical rows and macros used in the manuscript. See the [data dictionary](DATA_DICTIONARY.md) for units, sources, missing values and scope.

## Reference checks

- The ten endpoints account for 1,566 calls with 5,349,692 input and 735,564 generated tokens. Of 50 repository attempts, 31 submitted a patch and 29 passed. Among 1,040 proposal decisions, 568 matched under strict scoring and 641 under post hoc explicit-choice scoring.
- Across eight calibration issues, the fitted scalar and three-phase models have mean absolute errors of 0.681 and 0.160 Wh per attempt. This comparison uses repository-grouped cross-validation within the calibration set.
- For a review-heavy quarter at 50% delegation, the median facility demand is 8.34 Wh in the reference scenario. The ten endpoint profiles yield medians from 7.59 to 70.27 Wh. This range reflects choices of token demand under the same serving proxy.

## Reuse

Cite the six authors, paper title, Data S1, the repository and the commit used. The earlier AGU poster has a separate citation and assumptions. Project-authored code is under the [MIT license](LICENSE). Original research data, figures and text follow the repository’s [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/). Credit the authors, link the source and license, and indicate changes. Third-party content, dependencies, trademarks, benchmarks and model weights retain their respective terms.
