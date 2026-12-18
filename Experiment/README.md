# Earlier AGU poster experiments

These measurements belong to the earlier poster study. They use different workloads and accounting conventions from the Energies article.

- [Token demand](exp1_results/exp1_raw.csv) covers 270 older attempts. See the [sampling and reconstruction method](exp1_summary.md). The outcome field was unmeasured. Run `python exp1_token_consumption/summarize.py` from this directory for descriptive statistics.
- [GPU measurements](exp2_results/) cover fixed requests with 8,192 input tokens, 1,024 generated tokens and a 5,440-token shared prefix at client concurrency limits of 1 and 64. The time series and benchmark summaries support [per-cell results](exp2_results/exp2_raw.csv). The analysis scripts in `exp2_token_gen/` process recorded data offline.
- [Poster inputs](final_results/exp2_supply_all_cells.csv) feed the [poster model](../AGU_Token/numerical/README.md).

The public analysis starts at the recorded measurements. Deployment and collection scripts are excluded.
