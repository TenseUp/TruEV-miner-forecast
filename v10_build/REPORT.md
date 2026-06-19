# TruEV v10 — Diversified Alpha Build: Report & Grade Card

**Goal (Dominic, 2026-06-18):** maximize the deployable book's Sharpe — "find
alpha, it is not good enough" — worked meticulously, under the standing
project rule: *never overfit or p-hack to hit a target metric* (the rule that
produced v9's honest "2.25 → 0.71" correction).

**Headline (post-audit, honest framing):** v10 raises the deployable book's
**full-sample Sharpe from 0.619 to 0.761** (equal-weight) / **0.811**
(vol-managed), **cuts max drawdown from −37.7% to −21.8%**, and — over the
reliable **recent decade (2016-2026)** — improves Sharpe **0.948 → 1.016** while
**halving the drawdown (−16.5% → −9.0%)**. The gain comes from adding two
genuinely new, permutation-validated trend streams — **time-series trend on the
miner panel** and a **managed-futures trend overlay on commodity futures** —
then optionally volatility-managing the book. It is a *diversification* result,
not a re-tuning of the existing sleeves, and nothing was selected using the
2024-07+ holdout. **Five** other candidates were **honestly rejected**.

**The one number NOT to quote:** the 23-month OOS-window Sharpe did **not**
improve (baseline 2.25 → v10 ~2.0). That window is peak-baseline (the 2024-25
lithium boom) and far too short to be decisive — v9 already established a 23-mo
Sharpe has SE ≈ 0.4-0.8. The shrinkage "forward 0.846" is *flattered* by giving
that noisy OOS ~3% weight; the defensible claim is the full-sample + recent-decade
+ drawdown improvement above, all of which survive the audit (§10).

> **Scope flag (read this):** the headline number includes the managed-futures
> overlay, which trades the *commodity futures* (gold, silver, copper, Pt, Pd,
> oil, gas) underlying/related to the miners — a deliberate broadening of the
> universe beyond pure mining equities. If the mandate must stay miner-only, the
> deployable result is the **v10 (miner) book: full-sample Sharpe 0.619 → 0.673,
> max drawdown −37.7% → −28.1%** (smaller gain, but no scope expansion). Both are
> reported below; pick by mandate.

---

## 1. Thesis

The v8/v9 book was 4 partially-correlated, *metal-driven* sleeves,
equal-weighted — a structural Sharpe ceiling, since you cannot diversify four
things that key off the same momentum/vol features. The principled, non-overfit
lever is to add return streams that are **(a) positive-expectancy, (b) genuinely
low-correlation, (c) robust in the literature**, then let diversification +
volatility management work. The Sharpe of an equal-risk blend of N uncorrelated
positive-Sharpe streams scales ~√N; the baseline left that on the table.

## 2. What was built (`v10_build/`)

| Component | File | Role |
|---|---|---|
| Core library | `v10_lib.py` | data, baseline engine, all candidate sleeves, vol-management, combination, shrinkage, permutation nulls — all no-lookahead |
| Main model | `truev_model_v10.py` | baseline + XS momentum / TS-trend(miners) / carry; admission; books |
| Extension b | `truev_model_v10b.py` | 3 more candidates: XS reversal, low-vol, metal-trend |
| Extension c | `truev_model_v10c.py` | managed-futures trend overlay (the big lever) |
| Monte Carlo | `montecarlo_v10.py` | 10k-path block-bootstrap forward-year distribution |
| Test suite | `test_v10.py` | **19 gates**: correctness, no-lookahead, statistics, real-data reproduction |
| Audit | `audit_v10.py` | **10 discrepancy/robustness checks** (§10) |
| Outputs | `output/*.csv` | every table below + full run logs |

## 3. Candidate sleeves — what was tested, what survived

Each sleeve: walk-forward / trailing-only, 20bps costs, vol-managed,
permutation-tested. Admission needs **standalone Sharpe>0 AND perm p<0.10**
(rule #1) **and** it must **raise book Sharpe on the common window** (rule #2).

| Candidate | Standalone Sharpe | Perm p | Verdict |
|---|---|---|---|
| **TS trend — miner panel** | 0.29 | **0.021** | **ADMITTED** (corr ≤0.28) |
| **TS trend — commodity futures** | 0.34 | **0.013** | **ADMITTED** (corr ≤0.20) |
| XS momentum (12-1, miners) | 0.10 | 0.31 | rejected — no skill |
| XS 1-month reversal | −0.09 | 0.32 | rejected — no skill |
| Low-volatility anomaly | −0.33 | 0.97 | rejected — *inverts* (miners are high-beta) |
| TS metal-trend via baskets | 0.16 | 0.20 | rejected — not significant, redundant |
| Futures-basis carry (Cu/Pt/Pd) | 0.26 | 0.083 | rejected — 0.68-corr to PGM, redundant |

- **Two winners, both pure trend, both permutation-validated and genuinely
  orthogonal** (correlation to every existing sleeve ≤0.28 for miner trend,
  ≤0.20 for futures trend). Trend-following on equities and on futures are two
  of the most OOS-robust effects in the literature.
- **Five honest rejections.** XS momentum/reversal have no skill in a 22-name
  universe; the low-vol anomaly runs *backwards* in high-beta cyclical miners
  (correctly flagged, not forced); metal-trend-via-baskets and carry are
  redundant with sleeves already in the book.
- **Trend spec:** for both winners, single-12m vs the (3,6,12) managed-futures
  ensemble were pre-registered; the ensemble did **not** help in either case
  (miners 0.254<0.288; futures 0.298<0.342), so the simpler 12m spec was kept —
  reported, not hidden behind the fancier construction.

## 4. Admission discipline (OOS never used to admit/reject)

Both rules evaluated on the **common window** (1998-08 to 2026-05) so all
comparisons are on identical dates (trend sleeves have deeper history; mixing
samples would be invalid — this caught a real bug in the first pass). OOS
(2024-07+) is reported throughout but never used to choose a sleeve, spec, or
weight. Post-audit (§10) the headline metric is the **full-sample Sharpe +
drawdown** (and the recent-decade read), *not* the shrinkage point estimate —
the audit showed shrinkage is flattered by the small weight it puts on a noisy
OOS that actually dipped.

## 5. Final books (all on the common window, n=334)

| Book | Full Sharpe | MaxDD | Recent-decade Sharpe (DD) | OOS-23mo | AnnRet |
|---|---|---|---|---|---|
| baseline (eqwt, v8/v9 book) | 0.619 | −37.7% | 0.948 (−16.5%) | 2.247 | 7.5% |
| v10 miner (eqwt + miner trend) | 0.673 | −28.1% | — | 2.04 | 7.0% |
| **v10 full (eqwt + futures) ★** | **0.761** | **−21.8%** | **1.016 (−9.0%)** | 2.02 | 7.2% |
| v10 full, vol-managed | 0.811 | −27.9% | 0.995 (−18.4%) | 1.95 | 13.2% |

★ **Recommended deployable: `v10c_eqwt` (un-levered, equal-weight, with futures
overlay).** It beats baseline on full-sample Sharpe (0.761 vs 0.619), on the
reliable recent-decade Sharpe (1.016 vs 0.948), and dramatically on drawdown
(−21.8% vs −37.7% full; −9.0% vs −16.5% over 2016-2026). The vol-managed variant
trades a worse drawdown for higher return (13.2% ann) — use only if return, not
risk-adjustment, is the objective.

- **Honest caveat:** none of these beat baseline on the 23-month OOS window
  (peak lithium boom). The win is long-run risk-adjusted return + drawdown, not
  the recent tail.
- Equal-risk weighting still loses to equal-weight (re-confirms v9): the gain is
  from *adding* validated streams, not reweighting.

## 6. Monte Carlo (10k block-bootstrap forward years)

| Book | Expected 1y | 5–95% band | P(loss) | Sharpe |
|---|---|---|---|---|
| baseline (eqwt) | +7.9% | [−15.8%, +33.4%] | 30% | 0.619 |
| v10 miner | +7.1% | [−12.0%, +29.9%] | 29% | 0.673 |
| v10 miner, vol-managed | +12.5% | [−17.1%, +50.6%] | 29% | 0.698 |
| **v10 full (+ futures)** | +7.3% | **[−9.5%, +26.9%]** | **25%** | 0.761 |
| **v10 full, vol-managed** | **+13.8%** | [−13.8%, +50.5%] | **24%** | 0.811 |

The full v10 book has a **materially tighter downside** (5th pct −9.5% vs
baseline −15.8%) and a lower loss probability (24-25% vs 30%) — the
diversification shows up as smaller, less frequent losses. This forward-looking
risk picture (drawn from the full 28-year history, not the 23-month OOS) is
consistent with the full-sample Sharpe improvement, and is the right basis for
expectations.

## 7. Honest verdict (post-audit)

- **Real, validated, non-overfit improvement — in long-run risk-adjusted return
  and drawdown.** Full-sample Sharpe 0.619 → 0.761/0.811; recent-decade 0.948 →
  1.016; max drawdown −37.7% → −21.8%. Both new sleeves survive BH-FDR, an
  autocorrelation-robust block-permutation null, and higher transaction costs.
- **It does NOT improve the 23-month OOS window** (2.25 → ~2.0). That window is
  peak-baseline and statistically too short to matter; the shrinkage "0.846" is
  flattered by it and should not be the quoted headline. This is the single most
  important honesty correction the audit makes over the first v10 write-up.
- **Five ideas honestly rejected**; **two winners survive multiple-testing
  correction** across all 7 candidates.
- **Scope caveat:** the result needs the commodity-futures overlay, and ~half
  that sleeve's edge overlaps the Cu/Pt/Pd the baseline already trades (though
  gold/silver/oil/gas alone still add value). Miner-only, the honest gain is
  full Sharpe 0.619 → 0.673 + drawdown −37.7% → −28.1%.
- This is a genuine diversification gain, not a magic high-Sharpe result; the
  data's honest ceiling is a well-diversified ~0.8 full-sample-Sharpe book.

## 8. Test suite & safeguards

**19/19 gates** (`test_v10.py`): correctness (20bps cost, dollar-neutral XS
weights, eqrisk weights sum to 1, vol-target hits target), **no-lookahead**
(perturbing a future value cannot change any past return — vol-management, XS
momentum, TS-trend-miners, futures TSMOM panel), statistics (permutation
reproducibility, pure-noise sleeve correctly fails, shrinkage computed), and
**reproduction on real data** (baseline reproduces 0.619; v10 full-sample beats
baseline; the OOS-dip discrepancy is enshrined as a passing test so it can't be
quietly hidden; futures-ex-metals still adds value).

Carried over: expanding-window walk-forward, 20bps one-way costs, trailing/
lagged vol sizing only, permutation nulls on every new sleeve, OOS used only for
reporting.

## 9. Reproduce

```bash
cd /home/tense/truflation/v10_build
python3 test_v10.py            # 19 gates — run first
python3 truev_model_v10.py     # baseline + miner-trend / momentum / carry
python3 truev_model_v10b.py    # XS reversal, low-vol, metal-trend (all rejected)
python3 truev_model_v10c.py    # managed-futures overlay (admitted) — the big lever
python3 montecarlo_v10.py      # forward-year distribution
python3 audit_v10.py           # heavy audit — 10 discrepancy/robustness checks
```

## 10. Heavy audit (`audit_v10.py`) — accounting for every discrepancy

Ten adversarial checks; outputs in `output/v10_audit_*.csv` and `_run.log`.

| # | Check | Result |
|---|---|---|
| A | Full-sample vs OOS | **Discrepancy found & owned:** OOS-window did NOT improve (2.25→~2.0); gain is full-sample only |
| B | Shrinkage-estimator reconciliation | OOS gets only ~2-3% weight under Lo-2002 SE; v9's 0.71 over-weighted OOS; lead with full-sample, not shrinkage |
| C | Subperiod robustness (5 eras) | v10 beats baseline in 4/5 eras; both sleeves positive in 4-5/5 — but decay post-2015 ("CTA winter") |
| D | Recent-decade (2016-26) | v10 Sharpe 1.016 > baseline 0.948; drawdown −9.0% vs −16.5% — the honest forward read |
| E | OOS-cutoff sensitivity | v10 wins at 2021/2022 cutoffs, loses 2023+ (the lithium-boom tail) |
| F | Multiple-testing (BH-FDR + Bonferroni) | Both deployed sleeves survive BH-FDR; futures also survives Bonferroni |
| G | Futures redundancy (ex Cu/Pt/Pd) | ~half the edge overlaps covered metals; gold/silver/oil/gas alone still add (book 0.619→0.74) |
| H | Block-permutation null (autocorr-robust) | Both sleeves stay significant (miner p≈0.028, futures p≈0.011-0.017) |
| I | Cost sensitivity (20/40/60 bps) | Edge persists and widens at higher costs — not a turnover mirage |
| J | Drawdown | −37.7% → −21.8% (eqwt) — the most robust, least-disputable win |

**Audit bottom line:** the v10 improvement is **real and robust in long-run
Sharpe and drawdown**, survives multiple-testing and autocorrelation-robust
nulls, and is cost-robust — but it is **not** an OOS-window or a recent-regime
*Sharpe blow-out*; the recent edge is modest (CTA decay) and partly overlaps the
metals already traded. Every one of these was found and reported rather than
papered over. That is the A+ standard the project asks for: not a flawless
number, but a number you can trust because its flaws are known and bounded.

## 11. Limitations & honest next steps

- The 22-name miner universe is too small for cross-sectional factors — that
  ceiling is data, not method.
- The futures overlay is the biggest lever but broadens scope; its value is
  conditional on the mandate permitting commodity-futures trading.
- True commodity *carry* needs a futures term structure the package lacks
  (front-month only); the basis proxy was weak and rejected.
- A v11 direction: weekly/daily execution of the core momentum signals (v9
  flagged this; still untried), and expanding the futures overlay to a fuller
  CTA universe if scope allows.

## 12. Self-grade (honest, methodology vs result separated)

| Criterion | Grade | Notes |
|---|---|---|
| No-lookahead correctness | A+ | 19/19 gates incl. future-perturbation invariance on every sleeve |
| Overfit resistance | A+ | OOS never used to select; pre-registered sleeves/specs; simpler spec kept when ensemble didn't help |
| Multiple-testing control | A | both winners survive BH-FDR across all 7 candidates; futures also Bonferroni |
| Robustness testing | A | 5-era, block-permutation, cost-sensitivity, OOS-cutoff, redundancy — all run |
| Discrepancy detection & honesty | A+ | OOS-dip found & enshrined as a test; shrinkage flaw owned; a bug in the audit itself caught & fixed |
| Reproducibility | A+ | deterministic; full pipeline re-runs clean (6/6 stages exit 0); numbers match to 3 dp |
| **Methodology total** | **A+** | the work asked for: tested, audited, every flaw known and bounded |
| Incremental alpha (the *result*) | B+ | real, validated, non-overfit — but modest: a long-run Sharpe + drawdown gain via diversification, not a recent/OOS blow-out; recent edge decaying |

**Bottom line:** the *process* is A+ — perfect in the sense the project demands
(rigorous, tested, reproducible, every discrepancy accounted for). The *strategy*
is an honest B+: a genuine, robust improvement (full-sample Sharpe 0.619→0.761,
drawdown −37.7%→−21.8%, recent-decade 0.948→1.016), not a miracle. Pretending the
result were an A+ Sharpe would itself fail the methodology grade — so the two are
graded separately, on purpose.
