# event_model_v9 — Event-Study Alpha Hunt + Headline-Number Audit

Successor to [event_model_v8](../event_model_v8/). Full write-up and grade card:
**[REPORT.md](REPORT.md)**. Expanded catalyst database (60 events) and per-metal
splits live in this directory (`catalyst_events_v9.csv`, `catalysts/`).

## Files
| File | What |
|---|---|
| `build_catalyst_db_v9.py` | Builds the 60-event source-verified catalyst DB (all 6 metals, 7 new event types) |
| `event_engine_v9.py` | Abnormal-return engine, CAAR/BMP/permutation tests, 5 pre-registered event features |
| `truev_model_v9.py` | Catalyst + price-shock studies, approaches A–D incremental tests, walk-forward, weekly overlay (E), deployable books |
| `montecarlo_v9.py` | Block-bootstrap 10k-path Monte Carlo (baseline vs every approach) |
| `audit_v9.py` | Discrepancy audit: bootstrap CI, historical percentile, OOS-cutoff sensitivity, sleeve correlation, risk-parity |
| `remediate_v9.py` | Root-causes cutoff sensitivity, tests 3 candidate sleeves, computes shrinkage forward-Sharpe |
| `remediate_v9b_volregime.py` | Pre-registered vol-regime feature-engineering test |
| `test_event_model_v9.py` | 31-test suite: correctness, no-lookahead, statistics, v9-specific gates |
| `output/` | All result CSVs |

## Run order
```bash
python3 build_catalyst_db_v9.py      # rebuild 60-event DB
python3 test_event_model_v9.py       # 31 gates — run first
python3 truev_model_v9.py            # studies + approaches A–E + books
python3 montecarlo_v9.py             # Monte Carlo (baseline vs approaches)
python3 audit_v9.py                  # discrepancy/robustness audit
python3 remediate_v9.py              # root-cause + candidate sleeves + shrinkage Sharpe
python3 remediate_v9b_volregime.py   # pre-registered feature test
```

## One-line finding
Event features (approaches A–E) add **no out-of-sample monthly forecasting alpha**
over existing price features — a second independent confirmation of v8's null on a
58% larger catalyst base. The real contribution is the **audit**: the previously
quoted "OOS Sharpe 2.25" is real but a statistically overstated forward
expectation (inflated by a 23-month sample and lithium's short price history). The
bias-corrected forward Sharpe is **~0.71**, and that limitation is proven to be a
hard data constraint, not a fixable pipeline bug. See REPORT.md.

## Key outputs
- `output/v9_verdict.csv` — OOS-based decision (KEEP BASELINE)
- `output/v9_book_comparison.csv` — baseline vs approaches A–D
- `output/v9_incremental_ols.csv` — does any event feature add to baseline?
- `output/v9_audit_cutoff_sensitivity.csv` — OOS Sharpe vs holdout cutoff
- `output/v9_remed_shrinkage_sharpe.csv` — bias-corrected forward Sharpe (~0.71)
- `output/v9_remed_candidate_sleeves.csv` — 3 replacement sleeves tested + rejected
- `output/v9_sim_montecarlo.csv` — Monte Carlo distribution
- `output/v9_catalyst_caar.csv` — catalyst CAAR by window + tests
