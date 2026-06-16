# TruEV Miner-Side Signal Study — Summary

**Question:** Can TruEV component metal prices/volatility forecast the stock
returns of exposed mining companies?

**Answer:** Yes — one signal is statistically validated and holds up across 30 years.

---

## Headline result

**Copper volatility → copper-miner returns.**

| Metric | Value | Plain meaning |
|---|---|---|
| q-value | **0.014** | Passes the significance bar (q<0.05) *after* correcting for multiple tests |
| Market-adjusted | **Yes** | It's real skill, not just "the market went up" |
| Cycle robustness | **8 of 8** | Profitable in every commodity cycle 1996–2026 |
| Deployable book Sharpe | **~1.36** | Risk/return of the combined copper+lithium strategy |
| Max drawdown | **−15%** | Worst peak-to-trough loss of that book |

A secondary signal — **lithium returns → lithium miners** — is strong but
largely tracks the broad market rather than adding independent skill, so we
treat it as a supporting satellite, not a core driver.

---

## What was done (research brief checklist — complete)

All items from `truEV supply side signals.docx` are delivered:

| Brief requirement | Result file |
|---|---|
| Full hypothesis ledger (every metal × feature × horizon) | [`results/v6_hypothesis_ledger.csv`](results/v6_hypothesis_ledger.csv) |
| Individual-miner screens | [`results/v6_individual_screens.csv`](results/v6_individual_screens.csv) |
| Market-excess controls + validated signal | [`results/v7_confirmatory_excess.csv`](results/v7_confirmatory_excess.csv) |
| Reverse lead-lag (do miners predict metals?) | [`results/v6_reverse_leadlag.csv`](results/v6_reverse_leadlag.csv) |
| Out-of-sample holdout test | [`results/v3_oos_results.csv`](results/v3_oos_results.csv) |
| "Not luck" permutation test | [`results/v3_permutation.csv`](results/v3_permutation.csv) |
| 30-year multi-cycle robustness | [`results/v5_copper_cycles.csv`](results/v5_copper_cycles.csv) |
| Deployable portfolio metrics | [`results/v4_two_bet_ensemble_metrics.csv`](results/v4_two_bet_ensemble_metrics.csv) |

Code that produces these is in [`scripts/`](scripts/).

---

## Simulated trading — what would this earn?

Simulated trading over a 12-month year, starting with $100,000. Three
illustrative traders (Alpha, Beta, Charlie) each got a different random sequence
of the model's **real, cost-adjusted historical monthly returns** (drawn in
3-month blocks so winning/losing streaks stay realistic). Behind them, a
10,000-run Monte Carlo gives the trustworthy estimate.

We ran this for **two versions** of the strategy:

- **Deployable book** (Copper + Lithium) — higher return, but the lithium part
  has only ~6 years of history (the 2020+ boom).
- **Copper-only** — the q=0.014 validated signal that holds up across 30 years.

### Side-by-side estimate — [`results/sim_montecarlo.csv`](results/sim_montecarlo.csv)

| Measure | Deployable book | Copper-only |
|---|---|---|
| **Expected 1-year return** | **+16.3%** | **+9.0%** |
| Median year | +15.1% | +7.1% |
| Typical range (25th–75th) | +5.8% to +25.5% | −4.7% to +20.9% |
| Chance of a losing year | **13%** | **35%** |
| History behind it | ~6 years | **~28 years** |
| Risk-adjusted quality (Sharpe) | 1.36 | 0.50 |

### How to read this

- **The two versions are a genuine trade-off, not better-vs-worse:**
  - The **book** earns more (~16%) and is *smoother* year-to-year (only a 13%
    chance of a down year) — but its track record is short, so that number is
    less proven.
  - **Copper-only** earns less (~9%) and is actually *bumpier* (35% chance of a
    down year, one sample trader lost 23%) — but it's backed by ~28 years of
    data and survives every commodity cycle. It is the *most trustworthy* signal,
    not the calmest one.
- **"Robust" ≠ "low risk."** Copper-only is robust because it works across
  decades, not because individual years are smooth. Its lower Sharpe (0.50) means
  noisier single-year outcomes.
- **Best single estimates: ~16% (book) and ~9% (copper-only).** These are
  averages over 10,000 simulated years — far more reliable than any one trader.
- **Why three traders, then 10,000?** Three shows outcomes genuinely vary with
  timing; 10,000 averages that luck out into a trustworthy figure.
- These are **projections from historical behaviour, not guaranteed returns.**
  A real deployment would likely blend the two: copper as the proven core,
  lithium as a higher-return satellite.

---

## Direct metal ↔ stock/ETF relationships

How closely each metal moves *with* a tradeable instrument in the same month
(correlation of monthly returns) — [`results/direct_relationships.csv`](results/direct_relationships.csv).

**Strongest real relationships (the useful ones):**

| Metal | Instrument | Correlation |
|---|---|---|
| Copper | **COPX** (copper-miners ETF) | **0.82** |
| Copper | PICK (broad miners ETF) | 0.74 |
| Copper | **FCX** (stock) | 0.64 |
| Platinum | SBSW / ANGPY / IMPUY (stocks) | ~0.60 |
| Copper | TECK / SCCO / HBM (stocks) | 0.52–0.62 |
| Nickel | XME (miners ETF) / VALE | ~0.45 |
| Lithium | LIT / stocks (ALB, SQM, LAC) | **only 0.17–0.28** |

**Two things to note:**

- **Copper has the cleanest direct link** — copper price and the copper-miner ETF
  (COPX) move together ~0.82. This matches our validated copper signal.
- **Lithium is surprisingly loose (~0.2).** Lithium miners barely track the spot
  lithium price month-to-month (the lithium ETF holds lots of battery/tech names,
  and the miners trade on growth expectations). This is *why* the lithium signal
  works through momentum rather than a tight direct link — another reason to keep
  it as a satellite, not a core.
- **Ignore the ~0.99 ETFs** (PPLT, PALL, CPER): those funds physically hold the
  metal, so the near-perfect correlation is mechanical, not a relationship.

---

## Honest limitations

1. The validated copper signal is **real and robust, but moderate** on its own
   (~0.5 Sharpe). Strength comes from its 30-year consistency.
2. The lithium signal's higher returns rest on a short (~6-year) history and are
   largely market-driven — promising, not yet proven.
3. We deliberately did **not** chase a higher headline number. When every
   possible signal combination is tested and properly corrected, only the
   pre-specified copper mechanism survives — which is the methodologically
   correct, defensible conclusion.

---


