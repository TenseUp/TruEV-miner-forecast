#!/usr/bin/env python3
"""
TruEV v9 — Monte Carlo on event-study books.

Block-bootstrap Monte Carlo comparing baseline vs each v9 approach:
  - 3-month blocks preserve momentum / drawdown clustering
  - 10,000 simulated 12-month years
  - Run for ALL books produced by truev_model_v9.py

Run AFTER truev_model_v9.py (which writes output/v9_book_*.csv).
"""

import os
import numpy as np
import pandas as pd

import event_engine_v9 as ee9
import truev_model_v3 as v3

OUT_DIR = ee9.OUT_DIR

START_CAPITAL = 100_000
HORIZON_M = 12
BLOCK = 3
N_PATHS = 10_000


def load_books():
    """Load all v9 books from CSV files."""
    books = {}
    for fname in os.listdir(OUT_DIR):
        if fname.startswith("v9_book_") and fname.endswith(".csv"):
            tag = fname.replace("v9_book_", "").replace(".csv", "")
            path = os.path.join(OUT_DIR, fname)
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                if len(df.columns) >= 1:
                    s = df.iloc[:, 0].dropna()
                    if len(s) >= 24:
                        books[tag] = s
            except Exception as e:
                print(f"  Warning: could not load {fname}: {e}")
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
          f"5-95% [{np.percentile(comp, 5):+.1%}, {np.percentile(comp, 95):+.1%}], "
          f"P(loss) {(comp < 0).mean():.0%}")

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
        print("No book CSVs found — run truev_model_v9.py first.")
        return

    print(f"Found {len(books)} books: {list(books.keys())}")

    all_traders, all_mc = [], []
    # Process in consistent order
    for tag in ["baseline", "A_drift", "B_typed", "C_spill", "D_crunch"]:
        if tag in books:
            tr, mc = simulate(tag, books[tag])
            all_traders += tr
            all_mc.append(mc)

    pd.DataFrame(all_traders).to_csv(os.path.join(OUT_DIR, "v9_sim_traders.csv"), index=False)
    pd.DataFrame(all_mc).to_csv(os.path.join(OUT_DIR, "v9_sim_montecarlo.csv"), index=False)

    # Side-by-side comparison
    v3.sec("SIDE-BY-SIDE — baseline vs v9 approaches")
    print(f"  {'book':<14}{'hist ann':>9}{'expected':>10}{'5-95% band':>22}{'P(loss)':>9}{'Sharpe':>8}")
    for mc in all_mc:
        print(f"  {mc['book']:<14}{mc['hist_ann_return_pct']:>8.1f}%{mc['expected_1y_return_pct']:>9.1f}%"
              f"   [{mc['pct05_return_pct']:>6.1f}%,{mc['pct95_return_pct']:>6.1f}%]"
              f"{mc['prob_losing_year_pct']:>8.0f}%{mc['sharpe']:>8.2f}")

    # Compare each approach vs baseline
    base_mc = next((mc for mc in all_mc if mc["book"] == "baseline"), None)
    if base_mc:
        print("\n  Deltas vs baseline:")
        for mc in all_mc:
            if mc["book"] != "baseline":
                d_exp = mc["expected_1y_return_pct"] - base_mc["expected_1y_return_pct"]
                d_sh = mc["sharpe"] - base_mc["sharpe"]
                d_loss = mc["prob_losing_year_pct"] - base_mc["prob_losing_year_pct"]
                better = "+" if d_sh > 0 else ""
                print(f"    {mc['book']:<12}: expected {better}{d_exp:+.1f}pp, "
                      f"Sharpe {better}{d_sh:+.2f}, P(loss) {d_loss:+.0f}pp")

    # Final summary
    best_approach = max(all_mc, key=lambda x: x["sharpe"]) if all_mc else None
    if best_approach:
        print(f"\n  Best Monte Carlo Sharpe: {best_approach['book']} ({best_approach['sharpe']:.2f})")

    print("\n  Saved: v9_sim_traders.csv, v9_sim_montecarlo.csv")


if __name__ == "__main__":
    main()
