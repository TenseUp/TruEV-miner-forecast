#!/usr/bin/env python3
"""
TruEV v10e — RESIDUALIZED futures-trend sleeve (pre-registered).

PRE-REGISTERED HYPOTHESIS (fixed before touching IS metrics):
  The v10c managed-futures overlay's edge ~half-overlaps the Cu/Pt/Pd the
  baseline already trades (audit §G). Hedging that overlap out *causally*
  should isolate a genuinely orthogonal alpha residual that (H1) keeps
  standalone Sharpe>0, (H2) clears perm p<0.10, (H3) has |corr|<=~0.15 to
  every admitted sleeve, and (H4) raises the equal-weight book Sharpe on the
  common window W. PARAMS FIXED: hedge set = {4 baseline + miner trend};
  expanding OLS, min_train=36, trailing-only betas; futures spec = single-12m
  (the spec the audit flagged); 20bps; vol-managed residual.
  DECISION RULE: admit iff H1&H2&H3&H4. If marginal OOS is noise or any gate
  fails -> DROP. No negotiating the gate.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import v10_lib as L

OUT = L.OUT_DIR
def sec(t): print(f"\n{'='*84}\n  {t}\n{'='*84}")


def residualize_wf(cand, book_panel, min_train=36, vol_manage=True):
    """Trade the part of `cand` orthogonal to `book_panel`, no-lookahead.

    At month t: beta = OLS(cand, book_panel) on rows STRICTLY before t
    (expanding, >=min_train obs); residual_t = cand_t - book_t @ beta.
    Both cand_t and book_t are realized at t; beta is known at t-1 -> causal.
    """
    df = pd.concat([cand.rename("c"), book_panel], axis=1).dropna()
    cols = list(book_panel.columns)
    if len(df) < min_train + 6:
        return pd.Series(dtype=float)
    out = {}
    for i in range(min_train, len(df)):
        tr = df.iloc[:i]                                   # rows < t only
        X = sm.add_constant(tr[cols].values, has_constant="add")
        beta = sm.OLS(tr["c"].values, X).fit().params     # [const, *cols]
        xrow = np.concatenate([[1.0], df[cols].iloc[i].values])
        out[df.index[i]] = float(df["c"].iloc[i] - xrow @ beta)
    s = pd.Series(out).sort_index()
    return L.volatility_manage(s) if vol_manage else s


def main():
    sec("v10e — residualized futures-trend sleeve (pre-registered)")
    data = L.load_all()
    mp, mm = data["miner_p"], data["miner_m"]
    base = L.baseline_sleeves(data)
    admitted = {**base, "TS_trend": L.ts_trend_miners(mp, mm, lookbacks=(12,))}
    base_book = L.combine(base, scheme="equal")
    W0, W1 = base_book.index.min(), base_book.index.max()
    def onW(s): return s[(s.index >= W0) & (s.index <= W1)].dropna()

    fut = L.ts_trend_futures(lookbacks=(12,))              # pre-registered 12m spec
    hedge = pd.concat(admitted, axis=1)
    resid = residualize_wf(fut, hedge, min_train=36, vol_manage=True)

    # H1/H2 — standalone skill of the residual
    sh   = L.sharpe(resid)
    oos  = L.sharpe(resid[resid.index >= L.OOS_START])
    p    = L.perm_pvalue_sign(resid, n=3000, seed=53)
    raw_sh = L.sharpe(fut)
    print(f"\n  raw futures-trend Sharpe   : {raw_sh:.3f}")
    print(f"  RESIDUAL Sharpe            : {sh:.3f} | OOS {oos:.3f} | perm p {p:.4f}"
          f"  (n={len(resid)})")
    H1, H2 = bool(sh > 0), bool(p < 0.10)

    # H3 — orthogonality (should collapse vs raw)
    sec("H3 — residual correlation to admitted sleeves (vs raw futures-trend)")
    cmp = pd.concat({**admitted, "raw_fut": fut, "resid_fut": resid}, axis=1).corr()
    print("\n  sleeve            raw_fut  resid_fut")
    for k in admitted:
        print(f"  {k:<16} {cmp.loc[k,'raw_fut']:>7.2f} {cmp.loc[k,'resid_fut']:>10.2f}")
    H3 = bool(cmp.loc[list(admitted), "resid_fut"].abs().max() <= 0.15)

    # H4 — does the residual raise the book Sharpe on W?
    sec("H4 — book Sharpe(W): admitted vs admitted + residual")
    v10_sh  = L.sharpe(onW(L.combine(admitted, scheme="equal")))
    trial   = {**admitted, "Resid_fut": resid}
    v10e_sh = L.sharpe(onW(L.combine(trial, scheme="equal")))
    H4 = bool(v10e_sh >= v10_sh)
    print(f"\n  v10 book Sharpe(W)         : {v10_sh:.3f}")
    print(f"  + Resid_fut Sharpe(W)      : {v10e_sh:.3f}  (delta {v10e_sh - v10_sh:+.3f})")

    admit = H1 and H2 and H3 and H4
    sec("PRE-REGISTERED GATE")
    for nm, ok in [("H1 Sharpe>0", H1), ("H2 perm p<0.10", H2),
                   ("H3 |corr|<=0.15", H3), ("H4 raises book", H4)]:
        print(f"  {nm:<22}: {'PASS' if ok else 'FAIL'}")
    print(f"\n  DECISION: {'ADMIT residualized sleeve' if admit else 'DROP — gate not cleared'}")

    kept = trial if admit else admitted
    sec("BOOK COMPARISON (common window)")
    books = {"baseline_eqwt": onW(base_book),
             "v10c_eqwt":     onW(L.combine({**admitted, 'Futures_trend': fut}, 'equal')),
             "v10e_eqwt":     onW(L.combine(kept, scheme="equal"))}
    rows = []
    for nm, b in books.items():
        pf, shk = L.perf(b, nm), L.shrinkage_sharpe(b)
        rows.append({"book": nm, "sharpe": pf["sharpe"], "max_dd": pf["max_dd"],
                     "oos_sharpe": shk["oos_sharpe"], "n": pf["n"]})
        print(f"  {nm:<16} Sharpe {pf['sharpe']:>6.3f}  MaxDD {pf['max_dd']:>7.3f}"
              f"  OOS {str(shk['oos_sharpe']):>6}  n={pf['n']}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10e_book_comparison.csv"), index=False)
    print("\n  OOS never used to admit/reject. Marginal OOS = noise -> not a tiebreaker.\n")
    return {"admitted": admit, "resid_sharpe": round(sh, 3), "perm_p": round(p, 4)}


if __name__ == "__main__":
    main()
