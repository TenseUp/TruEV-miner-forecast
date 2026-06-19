# event_model_v10 — Diversified Alpha Build

Successor to v9. Goal: maximize the deployable book's Sharpe by adding
genuinely orthogonal, permutation-validated return streams + volatility
management — **not** by re-tuning existing sleeves or touching the holdout.
Full write-up and grade card: **[REPORT.md](REPORT.md)**.

## Files
| File | What |
|---|---|
| `v10_lib.py` | Core: data, baseline engine, all candidate sleeves, vol-management, combination, shrinkage Sharpe, permutation nulls — all no-lookahead |
| `truev_model_v10.py` | Baseline + XS momentum / TS-trend(miners) / carry; admission; books |
| `truev_model_v10b.py` | 3 more candidates: XS reversal, low-vol, metal-trend (all rejected) |
| `truev_model_v10c.py` | Managed-futures trend overlay (admitted) — the big lever |
| `montecarlo_v10.py` | 10k-path block-bootstrap forward-year distribution |
| `audit_v10.py` | Heavy audit — 10 discrepancy/robustness checks |
| `test_v10.py` | 19 gates: correctness, no-lookahead, statistics, real-data reproduction |
| `output/` | All result CSVs + full run logs |

## Run order
```bash
python3 test_v10.py            # 19 gates — run first
python3 truev_model_v10.py     # baseline + miner-trend / momentum / carry
python3 truev_model_v10b.py    # XS reversal, low-vol, metal-trend (all rejected)
python3 truev_model_v10c.py    # managed-futures overlay (admitted) — the big lever
python3 montecarlo_v10.py      # forward-year distribution
python3 audit_v10.py           # heavy audit
```

## One-line finding (post-audit, honest)
Recommended book **`v10c_eqwt`**: full-sample Sharpe **0.619 → 0.761**,
recent-decade (2016-26) Sharpe **0.948 → 1.016**, max drawdown **−37.7% → −21.8%**
(−16.5% → −9.0% recent) — via two validated orthogonal trend sleeves (miner TS
trend, perm p=0.021; managed-futures overlay, perm p=0.013; both survive BH-FDR,
block-permutation, and cost stress). **What it does NOT do:** beat the noisy
23-month OOS window (2.25→~2.0, peak-baseline) — so the gain is long-run Sharpe +
drawdown, not the recent tail; don't quote the shrinkage "0.846". Five candidates
honestly rejected; ~half the futures edge overlaps already-traded Cu/Pt/Pd. OOS
never used to select. See **[REPORT.md](REPORT.md)** §10 for the full audit.

## Key outputs
- `output/v10c_verdict.csv` / `v10_verdict.csv` — final decisions + deltas
- `output/v10c_book_comparison.csv` — baseline vs v10 books (full/OOS/forward)
- `output/v10c_candidate.csv`, `v10_new_sleeves.csv`, `v10b_candidates.csv` — each sleeve: Sharpe, OOS, perm p, admit?
- `output/v10c_correlation.csv` — diversification matrix
- `output/v10_montecarlo.csv` — forward-year distribution
- `output/*_book_*.csv` — per-book monthly return series
