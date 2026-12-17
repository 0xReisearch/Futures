# Futures

Verified out-of-sample evaluation traces, summary scorecards, and zero-dependency verification script accompanying **Mirai: Futures in a Moving World** (*Adapt-1 0.2 \<Mirai\>*), published by Rei Labs.

Every prediction in these traces was generated causally before its outcome was observed. All cohort, feed, event, and record identifiers are anonymized, and fault-injection state-repair benchmarks are strictly segregated from unmodified real-world benchmarks.

## Quick Verification

Requires only Python 3 (standard library, zero third-party dependencies):

```bash
python3 verify_traces.py
```

`verify_traces.py` checks SHA-256 checksums, row/column counts, and finite values across all 38 trace CSVs and 18 summary table CSVs, and recomputes the reported metrics across Sections 1 through 6 directly from the out-of-sample trace files.

## Directory Layout

| Path | Class | Files | Contents |
| :--- | :--- | :---: | :--- |
| `traces/01_joint_tails/` | Unmodified empirical | 11 | 11 multivariate baskets (3,500 out-of-sample steps): 5 institutional financial baskets (1,820 steps, incl. 3 deep-archive baskets starting from 924 stored days), 2 physical networks (Pacific Northwest river gauges & Gulf of Mexico storm buoys, 560 steps), and 4 heavy-tail mixed baskets (1,120 steps). |
| `traces/02_constrained_probabilities/` | Unmodified empirical | 2 | Delaware River flood exceedance ladder (100 flood events × 5 warning levels × 3 seeds = 1,500 rows per mode): Standard exceedance evaluation and Symmetric exceedance + complement evaluation. |
| `traces/03_unseen_networks/` | Unmodified empirical | 3 | Zero-shared-edge transfer across three networks, with three seeds each: Ohio River (5 of 28 gauges held out; 690 rows per seed), European power grid (3 of 14 zones held out; 1,080 rows per seed), and Upper Mississippi (6 of 33 gauges held out; 951 rows per seed). |
| `traces/04_cold_start_forecasting/` | Unmodified empirical | 5 | 62 held-out new series drawn from 120 disjoint cohorts starting from 15 observations and scored over 60 steps (3,720 steps): new Wikipedia articles (14 cohorts), new npm packages (14 cohorts), new USGS river gauges (14 cohorts), and new exchange spot listings (20 cohorts, single-series and cross-series tracks). |
| `traces/05_live_risk_planning/` | Unmodified empirical | 12 | Live CVaR risk planning over the full 9-point risk-weight sweep (`0.00` through `1.00`, covering both the 5-point primary frontier and 9-point fine frontier) across the 5 institutional baskets (1,820 steps, 120 live rule changes) and 4 cross-domain baskets including European electricity (2,180 steps, 3 seeds for stochastic comparators), plus policy under shock across 3 shock regimes (1,440 steps × 3 seeds). |
| `traces/06_atomic_state_repair_modified/` | **Modified fault-injection** | 5 | Strictly isolated modified-feed state-repair benchmarks: primary 12-hour exchange feed (40-bar injected sensor fault, 920 untouched scored bars × 3 seeds across 15 systems), 3 replication modified exchange feeds, and the 9-of-9 input bounds guard audit. |
| `summary_tables/` | Summary CSVs | 18 | Index (`00_index.csv`) and 17 summary scorecards matching the article figures and tables. |
| `MANIFEST.json` | Metadata | 1 | Complete file inventory, dataset segregation counts, row/column/byte counts, SHA-256 checksums, and fixed planning hypervolume reference points. |
| `verify_traces.py` | Verification script | 1 | Standalone Python 3 verification suite reproducing the article's reported metrics directly from the trace CSVs. |

## Conventions & Notes

- **Causality:** Every out-of-sample forecast or action at `step_index` / `eval_step` is scored strictly before the corresponding realized outcome enters the model state.
- **Anonymization:** Cohort identifiers (`wiki_01..14`, `npm_01..14`, `gauge_01..14`, `listing_01..20`), replication feed identifiers (`replication_feed_01..03`), flood event identifiers (`event_001..100`), record indices, and seed indices (`1..3`) are anonymized while preserving exact grouping, chronological ordering, and numerical reproducibility.
- **Benchmark segregation:** All 33 trace files under `traces/01_joint_tails/` through `traces/05_live_risk_planning/` (26 unique unmodified real-world datasets) use unmodified empirical data. Fault-injection state-repair experiments live exclusively under `traces/06_atomic_state_repair_modified/` (1 primary modified feed, 3 replication modified feeds, and 1 bounds-guard audit).
- **System naming:** `adapt1_*` columns denote native Adapt-1 configurations running standalone with zero pretraining and no external model wrapping. Comparison baselines are named directly (e.g., `chronos3_copula`, `chronos3`, `timesfm3`, `dcc_garch_t`, `catboost`, `catboost_cqr`, `catboost_mahalanobis`, `lightgbm`, `xgboost`, `mpnn`, `graphsage`, `pytorch_mlp`, `online_mlp`, `adwin_forest`, `online_ridge`, `ridge`, `bocpd`, `logistic_platt`, `climatology`, `random_walk`, `scenario_average`, `equal_weight`, `lagrangian_bandit`, `conformal_ridge`, `discounted_linucb`, `fixed_conservative_policy`).

## Links

- Documentation: https://docs.reilabs.org
- Contact: info@reilabs.org
