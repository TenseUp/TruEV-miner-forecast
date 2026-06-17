#!/usr/bin/env python3
"""
TruEV v8 — Monte Carlo on the event-enhanced book.

Block-bootstrap Monte Carlo (same method as the project's truev_sim_trading.py)
over the v8 deployable books produced by truev_model_v8.py:
  * 3-month blocks preserve momentum / drawdown clustering (realistic paths).
  * 10,000 simulated 12-month years -> expected return + uncertainty band.
  * Run for BOTH the baseline and the event-enhanced book so the event layer's
    *incremental* effect on the return distribution is explicit and honest.

These are estimates from historical signal behaviour, NOT guarantees. If the
enhanced book's distribution does not dominate baseline, that is reported as-is.

Run AFTER truev_model_v8.py (which writes output/v8_book_*.csv).
"""

import os
import numpy as np
import pandas as pd

import event_engine as ee  # for OUT_DIR + v3 section helper via ee.v3
v3 = ee.v3
OUT_DIR = ee.OUT_DIR

START_CAPITAL = 100_000
HORIZON_M = 12
BLOCK = 3
N_PATHS = 10_000


def load_books():
    books = {}
    for tag in ["baseline", "enhanced"]:
        path = os.path.join(OUT_DIR, f"v8_book_{tag}.csv")
        if not os.path.exists(path):
            continue
        s = pd.read_csv(path, index_col=0, parse_dates=True)[tag].dropna()
        if len(s) >= 24:
            books[tag] = s
    return books


def block_bootstrap_path(returns, horizon, rng, block=BLOCK):
    vals = returns.values
    if len(vals) <= block:
        return rng.choice(vals, size=horizon, replace=True)
    out = []
    while len(out) < horizon:
        start = rng.integers(0, len(vals) - block)
        out.extend(vals[start:start + block])
    return np.array(out[:horizon])


def run_trader(name, returns, rng):
    path = block_bootstrap_path(returns, HORIZON_M, rng)
    equity = [START_CAPITAL]
    for r in path:
        equity.append(equity[-1] * (1 + r))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    mdd = ((equity - peak) / peak).min()
    return {"name": name, "path": path, "end_capital": equity[-1],
            "return_pct": equity[-1] / START_CAPITAL - 1,
            "worst_month": path.min(), "max_dd": mdd}


def monte_carlo(returns, n=N_PATHS):
    return np.array([np.prod(1 + block_bootstrap_path(
        returns, HORIZON_M, np.random.default_rng(50_000 + i))) - 1
        for i in range(n)])


def simulate(tag, returns):
    ann = (1 + returns.mean()) ** 12 - 1
    shp = returns.mean() / (returns.std() + 1e-12) * np.sqrt(12)
    v3.sec(f"{tag.upper()} BOOK")
    print(f"  History: {len(returns)} months {returns.index[0].date()} -> {returns.index[-1].date()}")
    print(f"  Mean monthly {returns.mean():.3%}, ann vol {returns.std()*np.sqrt(12):.1%}, "
          f"Sharpe {shp:.2f}, hist ann return {ann:.1%}")

    traders = []
    for i, nm in enumerate(["ALPHA", "BETA", "CHARLIE"]):
        t = run_trader(nm, returns, np.random.default_rng(100 + i))
        traders.append(t)
        print(f"  {nm:<8} end ${t['end_capital']:,.0f}  return {t['return_pct']:+.1%}  "
              f"worst mo {t['worst_month']:+.1%}  maxDD {t['max_dd']:.1%}")

    comp = monte_carlo(returns)
    print(f"\n  Monte Carlo ({len(comp):,} yrs): expected {comp.mean():+.1%}, "
          f"median {np.median(comp):+.1%}, "
          f"5-95% [{np.percentile(comp,5):+.1%}, {np.percentile(comp,95):+.1%}], "
          f"P(loss) {(comp<0).mean():.0%}")

    trader_rows = [{"book": tag, "trader": t["name"], "end_capital": round(t["end_capital"]),
                    "return_pct": round(t["return_pct"]*100, 1),
                    "worst_month_pct": round(t["worst_month"]*100, 1),
                    "max_drawdown_pct": round(t["max_dd"]*100, 1)} for t in traders]
    mc_row = {"book": tag, "hist_ann_return_pct": round(ann*100, 1), "sharpe": round(shp, 2),
              "expected_1y_return_pct": round(comp.mean()*100, 1),
              "median_1y_return_pct": round(float(np.median(comp))*100, 1),
              "pct05_return_pct": round(float(np.percentile(comp, 5))*100, 1),
              "pct25_return_pct": round(float(np.percentile(comp, 25))*100, 1),
              "pct75_return_pct": round(float(np.percentile(comp, 75))*100, 1),
              "pct95_return_pct": round(float(np.percentile(comp, 95))*100, 1),
              "prob_losing_year_pct": round(float((comp < 0).mean())*100, 0),
              "worst_simulated_year_pct": round(float(comp.min())*100, 1),
              "best_simulated_year_pct": round(float(comp.max())*100, 1),
              "n_simulations": len(comp)}
    return trader_rows, mc_row


def main():
    books = load_books()
    if not books:
        print("No book CSVs found — run truev_model_v8.py first.")
        return
    all_traders, all_mc = [], []
    for tag in ["baseline", "enhanced"]:
        if tag in books:
            tr, mc = simulate(tag, books[tag])
            all_traders += tr
            all_mc.append(mc)

    pd.DataFrame(all_traders).to_csv(os.path.join(OUT_DIR, "v8_sim_traders.csv"), index=False)
    pd.DataFrame(all_mc).to_csv(os.path.join(OUT_DIR, "v8_sim_montecarlo.csv"), index=False)

    v3.sec("SIDE-BY-SIDE — baseline vs event-enhanced")
    print(f"  {'book':<12}{'hist ann':>9}{'expected':>10}{'5-95% band':>22}{'P(loss)':>9}{'Sharpe':>8}")
    for mc in all_mc:
        print(f"  {mc['book']:<12}{mc['hist_ann_return_pct']:>8.1f}%{mc['expected_1y_return_pct']:>9.1f}%"
              f"   [{mc['pct05_return_pct']:>6.1f}%,{mc['pct95_return_pct']:>6.1f}%]"
              f"{mc['prob_losing_year_pct']:>8.0f}%{mc['sharpe']:>8.2f}")
    if len(all_mc) == 2:
        d = all_mc[1]["expected_1y_return_pct"] - all_mc[0]["expected_1y_return_pct"]
        ds = all_mc[1]["sharpe"] - all_mc[0]["sharpe"]
        print(f"\n  Event layer delta: expected return {d:+.1f} pp, Sharpe {ds:+.2f}")
        print("  (positive => event integration improved the simulated distribution)")
    print("\n  Saved: v8_sim_traders.csv, v8_sim_montecarlo.csv")


if __name__ == "__main__":
    main()
