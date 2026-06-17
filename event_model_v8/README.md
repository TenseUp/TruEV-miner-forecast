# event_model_v8 — Event-Study Integrated Model

New model + outputs for the event-study integration. Full write-up and grade
card: **[REPORT.md](REPORT.md)**. Data lives in **[../event_studies/](../event_studies/)**.

## Files
| File | What |
|---|---|
| `event_engine.py` | Causal abnormal-return engine, CAAR, BMP/non-parametric/permutation tests, monthly event features |
| `truev_model_v8.py` | Catalyst + price-shock event studies, incremental-predictive test, walk-forward baseline vs enhanced, deployable books |
| `montecarlo_v8.py` | Block-bootstrap 10k-path Monte Carlo (baseline vs enhanced) |
| `test_event_model.py` | 18-test suite: correctness, no-lookahead, statistics |
| `output/` | All result CSVs + full run log |

## Run order
```bash
python3 test_event_model.py    # 18 gates — run first
python3 truev_model_v8.py      # studies + integration (writes output/v8_*.csv)
python3 montecarlo_v8.py       # Monte Carlo (reads v8_book_*.csv)
```

## One-line finding
Event reactions are statistically real (catalyst CAAR +2.3%, BMP t≈2.2;
copper/Pt/Li price-shock continuation) but add **no out-of-sample monthly
forecasting alpha** over existing price features — they de-risk slightly. Per the
project's no-overfit rule, **baseline stays deployable**; the event layer is a
validated confirmation/risk overlay. See REPORT.md §4.

## Key outputs
- `output/v8_catalyst_caar.csv` — catalyst CAAR by window + tests
- `output/v8_priceshock_caar.csv` — per-metal post-shock drift
- `output/v8_incremental_ols.csv` — does the event feature add to baseline?
- `output/v8_walkforward.csv` — baseline vs enhanced per sleeve
- `output/v8_book_{baseline,enhanced}.csv` — monthly book returns
- `output/v8_sim_montecarlo.csv` — Monte Carlo distribution
- `output/v8_verdict.csv` — OOS-based decision
