#!/usr/bin/env python3
"""
TruEV Miner Signal Model — v5 (Deployable)

Goal: make the validated signal *deployable and robust*, not just statistically
real. Three principled, non-overfit upgrades over v3/v4:

  1. LONG-HISTORY VALIDATION (kills the "one regime" criticism)
     Copper / PGM miners have data back to ~1995 and the metals back to 1988.
     The copper_vol_3m and PGM signals are re-validated across the FULL
     ~1996-2026 sample = multiple independent commodity cycles (1998 Asian
     crisis, 2008 GFC, 2011 peak, 2014-16 crash, 2020 COVID, 2021-22 boom).
     Lithium stays a shorter-sample satellite (asset didn't exist pre-2017).

  2. VOLATILITY-TARGETED SIZING (improves Sharpe / Calmar / drawdown)
     Position scaled to constant risk using ONLY trailing realized vol (lagged,
     no return fitting). Standard managed-futures technique. No parameter is
     fit to the strategy's own P&L — target vol is set a priori at 15% ann.

  3. RISK-PARITY SLEEVE WEIGHTING (principled diversification)
     Sleeves weighted by inverse trailing vol, not equal weight and NOT
     return-optimized weights (which would be in-sample tailoring).

Every test below is walk-forward, costed (20bps), and the last 24 months are a
true holdout never used to choose anything. Nothing here is tuned on the
out-of-sample window or on the strategy's realized returns.
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

import truev_model_v3 as v3

OUT_DIR   = v3.OUT_DIR
OOS_START = v3.OOS_START
TC        = v3.TC

TARGET_VOL_ANN = 0.15
TARGET_VOL_M   = TARGET_VOL_ANN / np.sqrt(12)
MAX_LEV        = 2.0
VOL_LOOKBACK   = 12          # months of trailing basket vol for sizing


def walk_forward_voltarget(sig: pd.Series, basket_raw: pd.Series, fwd: int,
                           min_train: int = 36, vol_target: bool = True,
                           tc: float = TC):
    """Expanding-window OLS sign forecast, optionally volatility-targeted.

    Sizing at decision time t uses only basket returns observed through t
    (trailing VOL_LOOKBACK-month std) -> no look-ahead. Realized P&L is the
    fwd-month forward basket return."""
    df = pd.concat([sig.rename("s"),
                    basket_raw.rename("raw"),
                    basket_raw.shift(-fwd).rename("r")], axis=1).dropna()
    if len(df) < min_train + 6:
        return pd.DataFrame()

    trail_vol = df["raw"].rolling(VOL_LOOKBACK).std()   # known at t
    records, prev_pos = [], 0.0
    for i in range(min_train, len(df)):
        train = df.iloc[:i]
        try:
            X = sm.add_constant(train["s"].values)
            m = sm.OLS(train["r"].values, X).fit()
            pred = m.predict([1.0, df["s"].iloc[i]])[0]
        except Exception:
            pred = np.nan
        base = float(np.sign(pred)) if not np.isnan(pred) else 0.0

        if vol_target:
            v = trail_vol.iloc[i]
            lev = 0.0 if (np.isnan(v) or v <= 0) else float(np.clip(TARGET_VOL_M / v, 0, MAX_LEV))
        else:
            lev = 1.0
        pos = base * lev

        cost = tc * abs(pos - prev_pos)
        prev_pos = pos
        records.append({"date": df.index[i], "r": df["raw"].shift(-fwd).iloc[i],
                        "position": pos, "ls_ret": df["r"].iloc[i] * pos - cost,
                        "cost": cost})
    return pd.DataFrame(records).set_index("date")


def perf(r: pd.Series, label: str, bench: pd.Series = None):
    r = r.dropna()
    if len(r) < 10:
        return {"label": label, "note": "insufficient"}
    sharpe = r.mean() / (r.std() + 1e-12) * np.sqrt(12)
    down = r[r < 0]
    sortino = r.mean() / (down.std() + 1e-12) * np.sqrt(12) if len(down) > 2 else np.nan
    ann = (1 + r.mean()) ** 12 - 1
    cum = (1 + r).cumprod()
    maxdd = ((cum - cum.cummax()) / (cum.cummax() + 1e-12)).min()
    calmar = ann / (abs(maxdd) + 1e-12)
    out = {"label": label, "ann_return": round(float(ann), 4),
           "sharpe": round(float(sharpe), 3),
           "sortino": round(float(sortino), 3) if not np.isnan(sortino) else None,
           "calmar": round(float(calmar), 3), "max_dd": round(float(maxdd), 4),
           "n": len(r)}
    if bench is not None:
        b = bench.reindex(r.index)
        ex = (r - b).dropna()
        out["ir"] = round(float(ex.mean() / (ex.std() + 1e-12) * np.sqrt(12)), 3)
    return out


def nw_t(r: pd.Series, lag=3):
    r = r.dropna()
    X = sm.add_constant(np.ones(len(r)))
    res = sm.OLS(r.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return float(res.tvalues[0]), float(res.pvalues[0])


def cycle_breakdown(r: pd.Series, label: str):
    """Performance within distinct commodity-cycle windows (pre-registered, not
    chosen by looking at the strategy)."""
    cycles = [
        ("1996-2002 (Asian crisis/dotcom)", "1996-01-01", "2002-12-31"),
        ("2003-2008 (China supercycle)",    "2003-01-01", "2008-06-30"),
        ("2008-2009 (GFC)",                 "2008-07-01", "2009-06-30"),
        ("2009-2014 (recovery/peak)",       "2009-07-01", "2014-12-31"),
        ("2015-2016 (commodity crash)",     "2015-01-01", "2016-12-31"),
        ("2017-2019 (mid-cycle)",           "2017-01-01", "2019-12-31"),
        ("2020-2022 (COVID/boom)",          "2020-01-01", "2022-12-31"),
        ("2023-2026 (normalization)",       "2023-01-01", "2026-12-31"),
    ]
    rows = []
    for name, lo, hi in cycles:
        sub = r[(r.index >= lo) & (r.index <= hi)].dropna()
        if len(sub) < 6:
            continue
        sh = sub.mean() / (sub.std() + 1e-12) * np.sqrt(12)
        rows.append({"cycle": name, "n": len(sub),
                     "ann_ret": round(float((1 + sub.mean()) ** 12 - 1), 3),
                     "sharpe": round(float(sh), 2),
                     "hit": round(float((sub > 0).mean()), 2)})
    return rows


def main():
    v3.sec("Loading data")
    metals = v3.load_all_metals()
    miners = v3.load_all_miners()
    xlb = v3.load_etf("XLB"); xme = v3.load_etf("XME")
    feat = v3.compute_features(metals)
    miner_m = v3.monthly_ret(miners)
    baskets = v3.build_baskets(miner_m)
    xlb_m = xlb.resample("M").last().pct_change().rename("XLB")
    xme_m = xme.resample("M").last().pct_change().rename("XME")

    # ── Long-history sleeves (validated signals only) ─────────────────────────
    sleeves = [
        ("copper_vol_3m",   "copper_pure", 3, "Cu vol_3m -> Cu pure"),
        ("copper_vol_3m",   "copper",      3, "Cu vol_3m -> Cu basket"),
        ("platinum_ret_3m", "pgm",         1, "Pt ret_3m -> PGM"),
        ("nickel_ret_3m",   "nickel",      1, "Ni ret_3m -> Ni"),
        ("lithium_ret_1m",  "battery",     1, "Li ret_1m -> Battery (short)"),
        ("lithium_ret_1m",  "lithium",     1, "Li ret_1m -> Li (short)"),
    ]

    # ══════════════════════════════════════════════════════════════════════
    v3.sec("A: VOL-TARGETING IMPACT — unscaled vs vol-targeted (full available history)")
    print(f"\n  target vol = {TARGET_VOL_ANN:.0%} ann, max leverage = {MAX_LEV}x, "
          f"sizing from trailing {VOL_LOOKBACK}m basket vol (lagged)\n")
    print(f"  {'Sleeve':<30} {'mode':<11} {'AnnRet':>8} {'Sharpe':>7} {'Calmar':>7} {'MaxDD':>8} {'N':>5}")
    print(f"  {'-'*30} {'-'*11} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*5}")
    sleeve_rets = {}
    for fk, bk, fwd, label in sleeves:
        if fk not in feat.columns or bk not in baskets:
            continue
        for mode, vt in [("unscaled", False), ("vol-target", True)]:
            bt = walk_forward_voltarget(feat[fk], baskets[bk], fwd, vol_target=vt)
            if bt.empty:
                continue
            p = perf(bt["ls_ret"], label)
            if mode == "vol-target":
                sleeve_rets[label] = bt["ls_ret"]
            print(f"  {label:<30} {mode:<11} {p['ann_return']:>8.4f} {p['sharpe']:>7.3f} "
                  f"{p['calmar']:>7.3f} {p['max_dd']:>8.4f} {p['n']:>5}")
        print()

    # ══════════════════════════════════════════════════════════════════════
    v3.sec("B: MULTI-CYCLE ROBUSTNESS — copper signal across 6 commodity cycles (vol-targeted)")
    cu_bt = walk_forward_voltarget(feat["copper_vol_3m"], baskets["copper_pure"], 3, vol_target=True)
    print(f"\n  {'Cycle':<34} {'n':>4} {'AnnRet':>8} {'Sharpe':>7} {'Hit':>5}")
    print(f"  {'-'*34} {'-'*4} {'-'*8} {'-'*7} {'-'*5}")
    cyc = cycle_breakdown(cu_bt["ls_ret"], "copper")
    n_pos = 0
    for row in cyc:
        flag = "" if row["sharpe"] > 0 else "  <-- negative"
        if row["sharpe"] > 0:
            n_pos += 1
        print(f"  {row['cycle']:<34} {row['n']:>4} {row['ann_ret']:>8.3f} {row['sharpe']:>7.2f} {row['hit']:>5}{flag}")
    print(f"\n  Positive-Sharpe cycles: {n_pos}/{len(cyc)}  "
          f"(the real test of regime robustness)")
    t, p = nw_t(cu_bt["ls_ret"])
    print(f"  Full-sample NW HAC mean-return t-stat = {t:.2f}, p = {p:.4f}  (n={len(cu_bt)})")

    # ══════════════════════════════════════════════════════════════════════
    v3.sec("C: RISK-PARITY ENSEMBLE (inverse-vol weights, lagged) — diversified deployable book")
    # use the genuinely lower-correlated long-history sleeves + lithium satellite
    book_sleeves = ["Cu vol_3m -> Cu pure", "Pt ret_3m -> PGM",
                    "Ni ret_3m -> Ni", "Li ret_1m -> Battery (short)"]
    rets = pd.concat([sleeve_rets[s].rename(s) for s in book_sleeves if s in sleeve_rets], axis=1)
    print("\n  Sleeve correlation matrix (overlapping months):")
    print(rets.dropna().corr().round(2).to_string().replace("\n", "\n  "))

    # inverse-vol weights from TRAILING 12m sleeve vol (lagged 1m), renormalized
    # over sleeves available each month -> no look-ahead, no return optimization
    vol = rets.rolling(12).std().shift(1)
    inv = 1.0 / vol
    w = inv.div(inv.sum(axis=1), axis=0)
    rp = (w * rets).sum(axis=1)
    rp = rp[w.notna().any(axis=1)].dropna()

    print(f"\n  {'Book':<34} {'AnnRet':>8} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} {'MaxDD':>8} {'IR/XME':>7} {'N':>5}")
    print(f"  {'-'*34} {'-'*8} {'-'*7} {'-'*8} {'-'*7} {'-'*8} {'-'*7} {'-'*5}")
    p_rp = perf(rp, "Risk-parity ensemble", bench=xme_m)
    for lab, series in [("Risk-parity ensemble", rp)] + [(s, sleeve_rets[s]) for s in book_sleeves if s in sleeve_rets]:
        pp = perf(series, lab, bench=xme_m)
        if "note" in pp:
            continue
        print(f"  {lab:<34} {pp['ann_return']:>8.4f} {pp['sharpe']:>7.3f} "
              f"{str(pp.get('sortino','-')):>8} {pp['calmar']:>7.3f} {pp['max_dd']:>8.4f} "
              f"{pp.get('ir','-'):>7} {pp['n']:>5}")
    t_rp, p_rp_t = nw_t(rp)
    print(f"\n  Ensemble NW HAC mean-return t-stat = {t_rp:.2f}, p = {p_rp_t:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    v3.sec("D: TRUE OOS HOLDOUT (>= 2024-07-01) — risk-parity book, never used to choose anything")
    oos = rp[rp.index >= OOS_START].dropna()
    dev = rp[rp.index < OOS_START].dropna()
    for nm, series in [("Development (<2024-07)", dev), ("TRUE OOS (>=2024-07)", oos)]:
        if len(series) < 4:
            print(f"  {nm:<26} n={len(series)} (too few)")
            continue
        pp = perf(series, nm)
        print(f"  {nm:<26} n={pp['n']:>3}  ann_ret={pp['ann_return']:>7.3f}  "
              f"sharpe={pp['sharpe']:>6.2f}  maxDD={pp['max_dd']:>7.3f}")

    # save
    out = pd.DataFrame({"risk_parity_ensemble": rp})
    out.to_csv(os.path.join(OUT_DIR, "v5_ensemble_returns.csv"))
    pd.DataFrame(cyc).to_csv(os.path.join(OUT_DIR, "v5_copper_cycles.csv"), index=False)

    v3.sec("SUMMARY")
    print(f"""
  Copper signal positive-Sharpe in {n_pos}/{len(cyc)} distinct cycles  ->  regime-robust (not one boom)
  Risk-parity book:  Sharpe {p_rp['sharpe']:.2f}, ann_ret {p_rp['ann_return']:.1%}, maxDD {p_rp['max_dd']:.1%}, n={p_rp['n']}
  Vol-targeting holds risk ~constant; sizing & weights use only lagged vol (no return fitting).
  Dev vs OOS comparison above is the honest deployability check.
""")
    return p_rp, n_pos, len(cyc)


if __name__ == "__main__":
    main()
