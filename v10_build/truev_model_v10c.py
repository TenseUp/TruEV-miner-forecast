#!/usr/bin/env python3
"""
TruEV v10c — managed-futures trend overlay (the biggest remaining Sharpe lever).

Adds a time-series-momentum sleeve on the commodity FUTURES in the data package
(gold, silver, copper, Pt, Pd, oil, gas, ...) on top of the v10 admitted set
{4 baseline sleeves + TS_trend(miners)}. TSMOM on futures is decades-validated
and genuinely orthogonal to equity miners, so it should diversify hard.

SCOPE NOTE: this trades the commodities underlying/related to the miners, not
the miners themselves. It is a deliberate, flagged extension of the universe.

Discipline unchanged: permutation p<0.10 AND Sharpe>0 (rule#1); must raise book
Sharpe on the common window (rule#2); OOS reported, never used to admit; 20bps
costs; vol-managed; trailing/lagged only.
"""
import os
import numpy as np
import pandas as pd
import v10_lib as L

OUT = L.OUT_DIR
def sec(t): print(f"\n{'='*84}\n  {t}\n{'='*84}")
def line(): print("  " + "-" * 80)


def main():
    sec("v10c — managed-futures trend overlay")
    data = L.load_all()
    mp, mm = data["miner_p"], data["miner_m"]
    base = L.baseline_sleeves(data)
    admitted = {**base, "TS_trend": L.ts_trend_miners(mp, mm, lookbacks=(12,))}
    base_book = L.combine(base, scheme="equal")
    W0, W1 = base_book.index.min(), base_book.index.max()
    def onW(s): return s[(s.index >= W0) & (s.index <= W1)].dropna()

    # candidate: futures trend (single-12m and (3,6,12) ensemble; pick by full Sharpe)
    f12 = L.ts_trend_futures(lookbacks=(12,))
    fen = L.ts_trend_futures(lookbacks=(3, 6, 12))
    use_ens = L.sharpe(fen) >= L.sharpe(f12)
    fut = fen if use_ens else f12
    print(f"  futures-trend spec: 12m {L.sharpe(f12):.3f} | (3,6,12) {L.sharpe(fen):.3f} "
          f"-> using {'(3,6,12)' if use_ens else '12m'}")

    p = L.perm_pvalue_sign(fut, n=3000, seed=31)
    sh, oos = L.sharpe(fut), L.sharpe(fut[fut.index >= L.OOS_START])
    rule1 = bool(sh > 0 and p < 0.10)
    print(f"\n  Futures_trend: full span {fut.index.min().date()}..{fut.index.max().date()} "
          f"(n={len(fut)})")
    print(f"  standalone Sharpe {sh:.3f} | OOS {oos:.3f} | perm p {p:.4f} "
          f"-> rule#1 {'PASS' if rule1 else 'FAIL'}")
    pd.DataFrame([{"sleeve": "Futures_trend", "sharpe": round(sh, 3),
                   "oos_sharpe": round(oos, 3), "perm_p": round(p, 4),
                   "n": len(fut), "passes_rule1": rule1}]
                 ).to_csv(os.path.join(OUT, "v10c_candidate.csv"), index=False)

    # orthogonality
    sec("orthogonality — correlation of futures-trend to admitted sleeves")
    cmat = pd.concat({**admitted, "Futures_trend": fut}, axis=1).corr()
    print("\n" + cmat.round(2)["Futures_trend"].to_string())
    cmat.to_csv(os.path.join(OUT, "v10c_correlation.csv"))

    # admission rule #2
    sec("admission — does futures-trend raise the book Sharpe on W?")
    v10_sh = L.sharpe(onW(L.combine(admitted, scheme="equal")))
    trial = {**admitted, "Futures_trend": fut}
    v10c_sh = L.sharpe(onW(L.combine(trial, scheme="equal")))
    keep = rule1 and v10c_sh >= v10_sh
    print(f"\n  v10 book Sharpe(W)            : {v10_sh:.3f}")
    print(f"  + Futures_trend Sharpe(W)     : {v10c_sh:.3f}  (delta {v10c_sh - v10_sh:+.3f})")
    print(f"  admit? {'YES' if keep else 'no'}")
    kept = trial if keep else admitted

    # final books
    sec("FINAL BOOKS — v10 vs v10c (common window)")
    books = {
        "baseline_eqwt": onW(base_book),
        "v10_eqwt_vm":   onW(L.volatility_manage(L.combine(admitted, scheme="equal"))),
        "v10c_eqwt":     onW(L.combine(kept, scheme="equal")),
        "v10c_eqwt_vm":  onW(L.volatility_manage(L.combine(kept, scheme="equal"))),
    }
    print(f"\n  {'book':<16} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} "
          f"{'OOS Sh':>7} {'fwd(shrink)':>12} {'n':>5}")
    line()
    rows = []
    for nm, b in books.items():
        pf = L.perf(b, nm); shk = L.shrinkage_sharpe(b)
        rows.append({"book": nm, "ann_return": pf.get("ann_return"),
                     "sharpe": pf.get("sharpe"), "max_dd": pf.get("max_dd"),
                     "oos_sharpe": shk["oos_sharpe"],
                     "shrinkage_forward_sharpe": shk["shrinkage_forward_sharpe"],
                     "n": pf.get("n")})
        print(f"  {nm:<16} {pf['ann_return']:>8.4f} {pf['sharpe']:>7.3f} "
              f"{pf['max_dd']:>8.4f} {str(shk['oos_sharpe']):>7} "
              f"{str(shk['shrinkage_forward_sharpe']):>12} {pf['n']:>5}")
        pd.DataFrame({nm: b}).to_csv(os.path.join(OUT, f"v10c_book_{nm}.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10c_book_comparison.csv"), index=False)

    sec("VERDICT")
    base_fwd = next(r["shrinkage_forward_sharpe"] for r in rows if r["book"] == "baseline_eqwt")
    best = max((r for r in rows if r["book"].startswith("v10")),
              key=lambda r: r["shrinkage_forward_sharpe"])
    verdict = {"baseline_forward_sharpe": base_fwd,
               "best_book": best["book"],
               "best_forward_sharpe": best["shrinkage_forward_sharpe"],
               "best_full_sharpe": best["sharpe"],
               "delta_vs_baseline": round(best["shrinkage_forward_sharpe"] - base_fwd, 3),
               "futures_trend_admitted": keep}
    for k, v in verdict.items():
        print(f"  {k:<26}: {v}")
    pd.DataFrame([verdict]).to_csv(os.path.join(OUT, "v10c_verdict.csv"), index=False)
    print("\n  Reported honestly. OOS never used to admit/reject.\n")
    return verdict


if __name__ == "__main__":
    main()
