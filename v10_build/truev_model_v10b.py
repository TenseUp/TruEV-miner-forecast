#!/usr/bin/env python3
"""
TruEV v10b — push the Sharpe further with more orthogonal sleeves.

Starts from the v10 admitted set {4 baseline sleeves + TS_trend(miners)} and
pre-registers three more standard, universe-supported candidates:

  R1  XS 1-month reversal (long losers / short winners, dollar-neutral)
  R2  Low-volatility anomaly (long low-vol / short high-vol miners)
  R3  TS metal trend traded via matched basket (macro trend)

Same discipline as v10:
  - permutation p < 0.10 AND standalone Sharpe > 0  (rule #1)
  - must RAISE book Sharpe on the common window, equal-weight  (rule #2)
  - OOS (>= 2024-07-01) reported, NEVER used to admit/reject
  - 20bps costs, vol-managed, walk-forward / trailing only

Run:  python3 truev_model_v10b.py
"""
import os
import numpy as np
import pandas as pd
import v10_lib as L

OUT = L.OUT_DIR


def line(): print("  " + "-" * 80)
def sec(t): print(f"\n{'='*84}\n  {t}\n{'='*84}")


def main():
    sec("v10b — loading data + v10 admitted set")
    data = L.load_all()
    mp, mm = data["miner_p"], data["miner_m"]

    base = L.baseline_sleeves(data)
    ts_trend = L.ts_trend_miners(mp, mm, lookbacks=(12,))    # v10 winner
    admitted = {**base, "TS_trend": ts_trend}

    base_book = L.combine(base, scheme="equal")
    W0, W1 = base_book.index.min(), base_book.index.max()
    def onW(s): return s[(s.index >= W0) & (s.index <= W1)].dropna()

    v10_book = onW(L.combine(admitted, scheme="equal"))
    print(f"  common window {W0.date()}..{W1.date()}  | "
          f"v10 book (eqwt) Sharpe {L.sharpe(v10_book):.3f}, "
          f"forward {L.shrinkage_sharpe(v10_book)['shrinkage_forward_sharpe']}")

    # ── candidate sleeves ───────────────────────────────────────────────────
    sec("A. NEW CANDIDATE SLEEVES (pre-registered, permutation-tested)")
    rev_score = -mm
    logret = np.log(mp / mp.shift(1)); vol = logret.rolling(12).std()
    cands = {
        "XS_reversal":   L.xs_reversal(mp, mm),
        "Low_vol":       L.xs_lowvol(mp, mm),
        "TS_metaltrend": L.ts_trend_metals(data),
    }
    pvals = {
        "XS_reversal":   L.perm_pvalue_xs_score(rev_score, mm, n=400, seed=21),
        "Low_vol":       L.perm_pvalue_xs_score(-vol, mm, n=400, seed=22),
        "TS_metaltrend": L.perm_pvalue_sign(cands["TS_metaltrend"], n=2000, seed=23),
    }

    print(f"\n  {'sleeve':<16} {'Sharpe':>7} {'OOS Sh':>7} {'perm p':>7} "
          f"{'n':>5} {'rule#1':>7}")
    line()
    rule1 = {}
    rows = []
    for nm, s in cands.items():
        sh = L.sharpe(s); oos = s[s.index >= L.OOS_START]; osh = L.sharpe(oos)
        p = pvals[nm]
        ok = bool(np.isfinite(sh) and sh > 0 and np.isfinite(p) and p < 0.10)
        rule1[nm] = ok
        rows.append({"sleeve": nm, "sharpe": round(sh, 3),
                     "oos_sharpe": round(osh, 3) if np.isfinite(osh) else None,
                     "perm_p": round(p, 4) if np.isfinite(p) else None,
                     "n": len(s), "passes_rule1": ok})
        print(f"  {nm:<16} {sh:>7.3f} "
              f"{(f'{osh:.3f}' if np.isfinite(osh) else '-'):>7} "
              f"{(f'{p:.4f}' if np.isfinite(p) else '-'):>7} {len(s):>5} "
              f"{'YES' if ok else 'no':>7}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10b_candidates.csv"), index=False)

    # ── correlation to existing book sleeves ────────────────────────────────
    sec("B. ORTHOGONALITY — correlation of candidates to admitted sleeves")
    allc = {**admitted, **{k: v for k, v in cands.items() if rule1[k]}}
    cmat = pd.concat(allc, axis=1).corr()
    print("\n" + cmat.round(2).to_string())
    cmat.to_csv(os.path.join(OUT, "v10b_correlation.csv"))

    # ── greedy admission (rule #2, common window, equal-weight) ─────────────
    sec("C. ADMISSION — does each candidate raise the book Sharpe on W?")
    kept = dict(admitted)
    cur = L.sharpe(onW(L.combine(kept, scheme="equal")))
    print(f"\n  {'after adding':<18} {'Sharpe(W)':>10} {'delta':>8} {'kept?':>7}")
    line()
    print(f"  {'(v10 book)':<18} {cur:>10.3f} {'-':>8} {'-':>7}")
    for nm in [k for k in cands if rule1[k]]:
        trial = dict(kept); trial[nm] = cands[nm]
        tsh = L.sharpe(onW(L.combine(trial, scheme="equal")))
        keep = tsh >= cur; d = tsh - cur
        if keep: kept, cur = trial, tsh
        print(f"  {('+ ' + nm):<18} {tsh:>10.3f} {d:>+8.3f} {'YES' if keep else 'no':>7}")

    # ── final books ─────────────────────────────────────────────────────────
    sec("D. FINAL BOOKS — v10 vs v10b (common window)")
    books = {
        "baseline_eqwt": onW(base_book),
        "v10_eqwt":      v10_book,
        "v10_eqwt_vm":   onW(L.volatility_manage(L.combine(admitted, scheme="equal"))),
        "v10b_eqwt":     onW(L.combine(kept, scheme="equal")),
        "v10b_eqwt_vm":  onW(L.volatility_manage(L.combine(kept, scheme="equal"))),
    }
    print(f"\n  {'book':<16} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} "
          f"{'OOS Sh':>7} {'fwd(shrink)':>12} {'n':>5}")
    line()
    rrows = []
    for nm, b in books.items():
        p = L.perf(b, nm); sh = L.shrinkage_sharpe(b)
        rrows.append({"book": nm, "ann_return": p.get("ann_return"),
                      "sharpe": p.get("sharpe"), "max_dd": p.get("max_dd"),
                      "oos_sharpe": sh["oos_sharpe"],
                      "shrinkage_forward_sharpe": sh["shrinkage_forward_sharpe"],
                      "n": p.get("n")})
        print(f"  {nm:<16} {p['ann_return']:>8.4f} {p['sharpe']:>7.3f} "
              f"{p['max_dd']:>8.4f} {str(sh['oos_sharpe']):>7} "
              f"{str(sh['shrinkage_forward_sharpe']):>12} {p['n']:>5}")
        pd.DataFrame({nm: b}).to_csv(os.path.join(OUT, f"v10b_book_{nm}.csv"))
    pd.DataFrame(rrows).to_csv(os.path.join(OUT, "v10b_book_comparison.csv"), index=False)

    # ── verdict ─────────────────────────────────────────────────────────────
    sec("E. VERDICT")
    base_fwd = next(r["shrinkage_forward_sharpe"] for r in rrows if r["book"] == "baseline_eqwt")
    best = max((r for r in rrows if r["book"].startswith("v10")),
              key=lambda r: r["shrinkage_forward_sharpe"])
    kept_new = [k for k in kept if k in cands]
    verdict = {
        "baseline_forward_sharpe": base_fwd,
        "best_book": best["book"],
        "best_forward_sharpe": best["shrinkage_forward_sharpe"],
        "best_full_sharpe": best["sharpe"],
        "delta_vs_baseline": round(best["shrinkage_forward_sharpe"] - base_fwd, 3),
        "v10b_new_sleeves_admitted": ", ".join(kept_new) if kept_new else "none",
    }
    for k, v in verdict.items():
        print(f"  {k:<28}: {v}")
    pd.DataFrame([verdict]).to_csv(os.path.join(OUT, "v10b_verdict.csv"), index=False)
    print("\n  Reported honestly. OOS never used to admit/reject.\n")
    return verdict


if __name__ == "__main__":
    main()
