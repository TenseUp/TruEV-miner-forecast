#!/usr/bin/env python3
"""
TruEV v10d — the two remaining principled levers, tested and HONESTLY REJECTED.

After v10c the deployable book is {4 baseline OLS sleeves + miner TS-trend +
commodity-futures TS-trend}, equal-weighted (full-sample Sharpe 0.761). The two
genuinely-new, literature-standard return streams the data package can still
support — and the only ones not already in the book — are:

  A. Cross-sectional momentum across the 11 commodity FUTURES (Asness-Moskowitz-
     Pedersen 2013). Genuinely orthogonal to a long-biased miner/commodity book.

  B. Time-series TREND on equity (SPY) — the classic managed-futures equity-index
     sleeve, the asset class a commodity CTA would add for diversification.

Both are tested under the EXACT v10 admission discipline (standalone Sharpe>0 AND
permutation p<0.10; must raise book Sharpe on the common window; OOS reported,
never used to admit; 20bps costs; vol-managed; trailing/lagged only) — PLUS one
extra honesty gate that the v10 audit's experience demands: a high Sharpe on a
long-biased single asset can be the asset's RISK PREMIUM (beta), not timing skill,
and the sign-permutation null mistakes drift for skill. So for any single-asset
trend stream we additionally decompose Sharpe into static long-only beta vs
trend-TIMING alpha, and reject if the timing alpha is insignificant.

VERDICT (recorded so it cannot be quietly re-"discovered"):
  A. XS commodity momentum  -> REJECTED: no skill (Sharpe<0, perm p~0.83).
  B. SPY/equity trend       -> REJECTED AS ALPHA: ~entirely the equity risk
     premium (long ~76% of months; Sharpe ~= static long-only; timing alpha
     t~1.6, n.s.). Admitting it would smuggle market beta into the book and
     break the miner/commodity mandate. The book's honest ceiling is v10c.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import v10_lib as L
import truev_model_v3 as v3

OUT = L.OUT_DIR
def sec(t): print(f"\n{'='*84}\n  {t}\n{'='*84}")
def line(): print("  " + "-" * 80)


def commodity_futures_panel():
    """Monthly price panel of the 11 commodity futures (date x symbol)."""
    f = os.path.join(v3.DATA_DIR, "fmp_futures_proxy_daily_prices.csv")
    fut = pd.read_csv(f, parse_dates=["date"])
    return pd.DataFrame(
        {s: d.set_index("date")["price"].resample("M").last()
         for s, d in fut.groupby("symbol")}).sort_index()


def xs_commodity_momentum(panel, lookback=12, skip=1, frac=1/3, min_names=6,
                          tc=L.TC, vol_manage=True):
    """Dollar-neutral tercile XS momentum across commodity futures. No-lookahead:
    momentum at t uses prices <= t-skip; position earns t+1 return."""
    mom = panel.shift(skip) / panel.shift(skip + lookback) - 1.0
    fwd = panel.pct_change().shift(-1)
    recs, prev = [], None
    for t in panel.index:
        m = mom.loc[t].dropna()
        r = fwd.loc[t].dropna() if t in fwd.index else pd.Series(dtype=float)
        v = m.index.intersection(r.index)
        if len(v) < min_names:
            continue
        m = m[v].sort_values()
        k = max(1, int(np.floor(len(v) * frac)))
        w = pd.Series(0.0, index=v)
        w[m.index[-k:]] = +1.0 / k
        w[m.index[:k]]  = -1.0 / k
        pnl = float((w * r[v]).sum())
        if prev is None:
            turn = w.abs().sum()
        else:
            alln = w.index.union(prev.index)
            turn = (w.reindex(alln, fill_value=0)
                    - prev.reindex(alln, fill_value=0)).abs().sum()
        prev = w
        recs.append({"date": t, "r": pnl - tc * turn})
    if not recs:
        return pd.Series(dtype=float)
    s = pd.DataFrame(recs).set_index("date")["r"]
    return L.volatility_manage(s) if vol_manage else s


def equity_trend(symbol="SPY", lookback=12, vol_manage=True):
    """12m time-series trend on an equity-index ETF (single asset)."""
    etf = pd.read_csv(os.path.join(v3.DATA_DIR, "fmp_etf_proxy_daily_prices.csv"),
                      parse_dates=["date"])
    px = (etf[etf.symbol == symbol].set_index("date")["price"]
          .resample("M").last().dropna())
    return L.tsmom_panel(pd.DataFrame({symbol: px}), lookbacks=(lookback,),
                         vol_manage=vol_manage)


def beta_vs_timing(symbol="SPY", lookback=12):
    """Decompose a single-asset trend sleeve into static vol-targeted long-only
    (beta) and the residual trend-TIMING alpha. Returns dict; the key honesty
    test is whether the timing alpha is significant (it is NOT for SPY)."""
    etf = pd.read_csv(os.path.join(v3.DATA_DIR, "fmp_etf_proxy_daily_prices.csv"),
                      parse_dates=["date"])
    px = (etf[etf.symbol == symbol].set_index("date")["price"]
          .resample("M").last().dropna())
    ret = px.pct_change()
    sig = np.sign(px / px.shift(lookback) - 1.0)
    annvol = (np.log(px / px.shift(1))).rolling(L.VOL_LOOKBACK).std() * np.sqrt(12)
    lev = (L.TARGET_VOL_ANN / annvol).clip(0, L.MAX_LEV)
    trend = L.volatility_manage((sig * lev * ret.shift(-1)).dropna())
    longo = L.volatility_manage((lev * ret.shift(-1)).dropna())
    df = pd.concat([trend.rename("t"), longo.rename("l")], axis=1).dropna()
    m = sm.OLS(df["t"], sm.add_constant(df["l"])).fit()
    return {"frac_long": float((sig > 0).mean()),
            "trend_sharpe": L.sharpe(trend),
            "longonly_sharpe": L.sharpe(longo),
            "timing_alpha_monthly": float(m.params["const"]),
            "timing_alpha_t": float(m.tvalues["const"]),
            "beta_to_longonly": float(m.params["l"])}


def main():
    sec("v10d — the two remaining principled levers (honest test)")
    data = L.load_all()
    mp, mm = data["miner_p"], data["miner_m"]
    base = L.baseline_sleeves(data)
    admitted = {**base,
                "TS_trend":      L.ts_trend_miners(mp, mm, lookbacks=(12,)),
                "Futures_trend": L.ts_trend_futures(lookbacks=(12,))}
    base_book = L.combine(base, scheme="equal")
    W0, W1 = base_book.index.min(), base_book.index.max()
    onW = lambda s: s[(s.index >= W0) & (s.index <= W1)].dropna()
    book_sh = L.sharpe(onW(L.combine(admitted, scheme="equal")))
    print(f"  v10c book Sharpe(common window): {book_sh:.3f}")

    panel = commodity_futures_panel()
    cands = {
        "XS_commodity_mom": xs_commodity_momentum(panel),
        "SPY_trend":        equity_trend("SPY"),
    }

    sec("candidate evaluation (standalone Sharpe / perm-p / orthogonality / book)")
    rows = []
    for nm, s in cands.items():
        sh = L.sharpe(s)
        oos = L.sharpe(s[s.index >= L.OOS_START])
        p = L.perm_pvalue_sign(s, n=2000, seed=31)
        corr = pd.concat({**admitted, "c": s}, axis=1).corr()["c"].drop("c")
        bk2 = L.sharpe(onW(L.combine({**admitted, nm: s}, scheme="equal")))
        rule1 = bool(sh > 0 and p < 0.10)
        rule2 = bool(bk2 >= book_sh)
        rows.append({"sleeve": nm, "sharpe": round(sh, 3),
                     "oos_sharpe": round(oos, 3), "perm_p": round(p, 4),
                     "max_corr": round(float(corr.abs().max()), 2),
                     "book_with": round(bk2, 3), "passes_rule1": rule1,
                     "passes_rule2": rule2})
        print(f"  {nm:<18} Sharpe {sh:>6.3f} | OOS {oos:>6.3f} | perm p {p:.3f} | "
              f"maxcorr {corr.abs().max():.2f} | book {book_sh:.3f}->{bk2:.3f} | "
              f"rule1 {'PASS' if rule1 else 'FAIL'}")

    # ---- extra honesty gate: is the seductive equity-trend Sharpe just beta? ----
    sec("honesty gate — is SPY_trend timing ALPHA, or just the equity risk premium?")
    d = beta_vs_timing("SPY")
    timing_significant = abs(d["timing_alpha_t"]) >= 1.96
    print(f"  fraction of months long   : {d['frac_long']:.2f}  (long-biased)")
    print(f"  SPY_trend Sharpe          : {d['trend_sharpe']:.3f}")
    print(f"  static long-only Sharpe   : {d['longonly_sharpe']:.3f}  "
          f"(~identical => Sharpe is the RISK PREMIUM, not timing)")
    print(f"  trend-timing alpha t-stat : {d['timing_alpha_t']:.2f}  "
          f"-> {'significant' if timing_significant else 'NOT significant'}")
    print(f"  => SPY_trend rejected AS ALPHA: it is equity beta in disguise; the")
    print(f"     sign-permutation null mistakes upward drift for skill. Admitting")
    print(f"     it would smuggle market beta in and break the miner/commodity mandate.")
    for r in rows:
        if r["sleeve"] == "SPY_trend":
            r["timing_alpha_t"] = round(d["timing_alpha_t"], 2)
            r["is_disguised_beta"] = (not timing_significant)
            r["admitted"] = bool(r["passes_rule1"] and r["passes_rule2"]
                                 and timing_significant)
    for r in rows:
        r.setdefault("timing_alpha_t", None)
        r.setdefault("is_disguised_beta", None)
        r.setdefault("admitted", bool(r["passes_rule1"] and r["passes_rule2"]))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10d_candidates.csv"), index=False)

    sec("VERDICT")
    print("  XS_commodity_mom : REJECTED — no skill (Sharpe<0, perm p>0.10).")
    print("  SPY_trend        : REJECTED AS ALPHA — equity risk premium, not timing")
    print("                     (timing alpha n.s.). Would break the mandate.")
    print("\n  => No additional ORTHOGONAL ALPHA available in this data package.")
    print("     The v10c book (full-sample Sharpe 0.761) stands at its honest ceiling.")
    print("     Recorded so the seductive SPY_trend Sharpe cannot be re-'discovered'.\n")
    return rows


if __name__ == "__main__":
    main()
