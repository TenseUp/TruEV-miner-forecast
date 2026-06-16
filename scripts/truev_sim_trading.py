#!/usr/bin/env python3
"""
TruEV — simulated live trading with the validated model.

Three traders (Alpha, Beta, Charlie) each trade a 12-month year using the
model's REAL historical net-of-cost monthly returns (vol-targeted, 20bps cost).
Each month is drawn by BLOCK bootstrap (3-month blocks) so momentum/streaks and
drawdown clustering are preserved — i.e. realistic paths, not iid noise.

Behind the 3 named traders, a 10,000-path Monte Carlo estimates the expected
annual return and its uncertainty band. These are estimates from historical
signal behaviour, NOT guarantees.
"""

import numpy as np
import pandas as pd
import truev_model_v3 as v3
import truev_model_v5 as v5

START_CAPITAL = 100_000
HORIZON_M     = 12
BLOCK         = 3


def strategy_returns():
    """Return both strategies' vol-targeted, costed monthly returns:
       - 'book'        : Copper+Lithium 50/50 (higher return, short lithium history)
       - 'copper_only' : the q=0.014 validated, 30-year-robust copper signal alone
    """
    metals = v3.load_all_metals(); miners = v3.load_all_miners()
    feat = v3.compute_features(metals); miner_m = v3.monthly_ret(miners)
    baskets = v3.build_baskets(miner_m)
    cu = v5.walk_forward_voltarget(feat["copper_vol_3m"], baskets["copper_pure"], 3, vol_target=True)["ls_ret"]
    li = v5.walk_forward_voltarget(feat["lithium_ret_1m"], baskets["battery"], 1, vol_target=True)["ls_ret"]
    book = (0.5 * cu + 0.5 * li).dropna()
    return {"book": book, "copper_only": cu.dropna()}


def block_bootstrap_path(returns, horizon, rng, block=BLOCK):
    vals = returns.values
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
    final_ret = equity[-1] / START_CAPITAL - 1
    mdd = ((equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)).min()
    return {"name": name, "path": path, "equity": equity,
            "return_pct": final_ret, "end_capital": equity[-1],
            "best_month": path.max(), "worst_month": path.min(), "max_dd": mdd}


def monte_carlo(returns, n=10_000):
    comp = np.array([np.prod(1 + block_bootstrap_path(returns, HORIZON_M,
                     np.random.default_rng(50_000 + i))) - 1 for i in range(n)])
    return comp


def simulate_strategy(label, tag, returns):
    """Run 3 named traders + Monte Carlo for one strategy; print + return rows."""
    ann = (1 + returns.mean()) ** 12 - 1
    shp = returns.mean() / returns.std() * np.sqrt(12)
    v3.sec(f"{label}")
    print(f"  History: {len(returns)} months, {returns.index[0].date()} -> {returns.index[-1].date()}")
    print(f"  Mean monthly = {returns.mean():.3%}, ann vol = {returns.std()*np.sqrt(12):.1%}, "
          f"Sharpe = {shp:.2f}, hist ann return = {ann:.1%}")

    traders = []
    for i, nm in enumerate(["ALPHA", "BETA", "CHARLIE"]):
        t = run_trader(nm, returns, np.random.default_rng(100 + i))
        traders.append(t)
        print(f"\n  {nm}: " + " ".join(f"{r:+.1%}" for r in t["path"]))
        print(f"     end ${t['end_capital']:,.0f}  return {t['return_pct']:+.1%}  "
              f"worst mo {t['worst_month']:+.1%}  maxDD {t['max_dd']:.1%}")
    print(f"\n  Average of 3 traders: {np.mean([t['return_pct'] for t in traders]):+.1%}")

    comp = monte_carlo(returns)
    print(f"\n  Monte Carlo (10,000 yrs): expected {comp.mean():+.1%}, median {np.median(comp):+.1%}, "
          f"25-75% [{np.percentile(comp,25):+.1%}, {np.percentile(comp,75):+.1%}], "
          f"P(loss) {(comp<0).mean():.0%}")

    trader_rows = [{"strategy": tag, "trader": t["name"], "start_capital": START_CAPITAL,
                    "end_capital": round(t["end_capital"]), "return_pct": round(t["return_pct"]*100, 1),
                    "worst_month_pct": round(t["worst_month"]*100, 1),
                    "max_drawdown_pct": round(t["max_dd"]*100, 1)} for t in traders]
    mc_row = {"strategy": tag,
              "hist_ann_return_pct": round(ann*100, 1), "sharpe": round(shp, 2),
              "expected_1y_return_pct": round(comp.mean()*100, 1),
              "median_1y_return_pct": round(float(np.median(comp))*100, 1),
              "pct25_return_pct": round(float(np.percentile(comp, 25))*100, 1),
              "pct75_return_pct": round(float(np.percentile(comp, 75))*100, 1),
              "pct05_return_pct": round(float(np.percentile(comp, 5))*100, 1),
              "pct95_return_pct": round(float(np.percentile(comp, 95))*100, 1),
              "prob_losing_year_pct": round(float((comp < 0).mean())*100, 0),
              "worst_simulated_year_pct": round(float(comp.min())*100, 1),
              "best_simulated_year_pct": round(float(comp.max())*100, 1),
              "n_simulations": len(comp)}
    return trader_rows, mc_row


def main():
    strats = strategy_returns()
    cases = [
        ("DEPLOYABLE BOOK — Copper+Lithium 50/50 (higher return, short Li history)", "book", strats["book"]),
        ("COPPER-ONLY — q=0.014 validated, 30-year-robust signal (conservative)",   "copper_only", strats["copper_only"]),
    ]
    all_traders, all_mc = [], []
    for label, tag, rets in cases:
        tr, mc = simulate_strategy(label, tag, rets)
        all_traders += tr; all_mc.append(mc)

    import os
    out = "/home/tense/truflation/supervisor_handoff/results"
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(all_traders).to_csv(os.path.join(out, "sim_traders.csv"), index=False)
    pd.DataFrame(all_mc).to_csv(os.path.join(out, "sim_montecarlo.csv"), index=False)

    v3.sec("SIDE-BY-SIDE")
    print(f"  {'strategy':<14}{'hist ann':>9}{'expected':>10}{'25-75% range':>18}{'P(loss)':>9}")
    for mc in all_mc:
        print(f"  {mc['strategy']:<14}{mc['hist_ann_return_pct']:>8.1f}%{mc['expected_1y_return_pct']:>9.1f}%"
              f"   [{mc['pct25_return_pct']:>5.1f}%,{mc['pct75_return_pct']:>5.1f}%]{mc['prob_losing_year_pct']:>8.0f}%")
    print("\n  Saved: sim_traders.csv, sim_montecarlo.csv (both strategies)")


if __name__ == "__main__":
    main()
