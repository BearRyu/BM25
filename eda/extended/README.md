# Extended score and ranking diagnostics

Run from the repository root:

```bash
python eda/score_diagnostics.py
```

This reads the frozen test split only. It does not rerun the model, select alpha, or alter the official results. It writes:

- `score_distributions.csv`: score summaries for judged-relevant, judged-non-relevant, and unjudged candidate pairs, separately for A/B/C.
- `query_rank_diagnostics.csv`: per-query Spearman rho, Kendall tau, full-order/top-10 changes, rank displacement, and within-query relevance-score margins.
- `token_latency_diagnostics.csv`: effective input-token volume and repeated end-to-end latency for the 16 preselected timing queries.
- `score_diagnostics_summary.json`: aggregate statistics and interpretation constraints.
- `score_distributions.png`, `score_and_rank_diagnostics.png`, `token_volume_latency.png`: diagnostic plots (requires `figures/requirements.txt`).

Use `--no-plots` to produce CSV/JSON without Matplotlib.

## Interpretation safeguards

1. Unjudged pairs are not treated as non-relevant; they form a separate group.
2. The score histograms are descriptive. Logit differences are not calibrated probabilities.
3. Within-query score margins are more interpretable than pooling raw scores across unrelated queries, but they are still descriptive.
4. Token-volume/latency association uses only the 16 queries selected for repeated timing. It is exploratory and cannot establish a causal latency effect.
5. A/B ranking identity is demonstrated only for this frozen candidate pool, model revision, dtype, and inference implementation.
6. These analyses do not replace the existing bootstrap contrasts or independent audit.

The script intentionally does not report a single global classification accuracy or ROC-AUC: the task is within-query ranking, and treating unjudged Cranfield pairs as negatives would introduce label noise.
