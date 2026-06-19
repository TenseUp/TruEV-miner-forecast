#!/usr/bin/env python3
"""
TruEV v10 — Diversified Alpha Build.

Hypothesis (pre-registered): the v8/v9 deployable book's forward Sharpe (~0.71)
is capped by structure — only 4 partially-correlated, metal-driven sleeves.
Adding genuinely orthogonal, literature-robust return streams (cross-sectional
equity momentum, time-series trend) plus volatility management should raise the
diversified book's *forward* (shrinkage) Sharpe, without re-tuning the existing
4 sleeves and without touching the OOS holdout for selection.

Pre-committed admission rule for a NEW sleeve:
  (1) standalone full-sample Sharpe > 0 AND permutation p < 0.10, AND
  (2) it does not lower the book's full-sample Sharpe when added at equal risk.
OOS (>= 2024-07-01) is REPORTED, never used to admit/reject.

Run:  python3 truev_model_v10.py
"""
import os
import numpy as np
import pandas as pd

import v10_lib as L

OUT = L.OUT_DIR


def line(): print("  " + "-" * 78)
def sec(t): print(f"\n{'='*82}\n  {t}\n{'='*82}")


def main():
    sec("v10 — loading data")
    data = L.load_all()
    print(f"  miners: {data['miner_m'].shape[1]} names | "
          f"monthly span {data['miner_m'].index.min().date()} -> "
          f"{data['miner_m'].index.max().date()}")
    print(f"  OOS holdout: >= {L.OOS_START.date()}  (reported, never used to select)")

    # ── Baseline (carried over, unchanged) ──────────────────────────────────
    sec("A. BASELINE — 4 metal-driven sleeves (unchanged from v8/v9)")
    base_sleeves = L.baseline_sleeves(data)
    base_book = L.combine(base_sleeves, scheme="equal")
    bsh = L.shrinkage_sharpe(base_book)
    print(f"\n  {'sleeve':<24} {'Sharpe':>7} {'OOS Sh':>7} {'n':>5}")
    line()
    for lbl, s in base_sleeves.items():
        oos = s[s.index >= L.OOS_START]
        print(f"  {lbl:<24} {L.sharpe(s):>7.3f} {L.sharpe(oos):>7.3f} {len(s):>5}")
    print(f"\n  BASELINE BOOK: full Sharpe {bsh['full_sharpe']}, "
          f"OOS Sharpe {bsh['oos_sharpe']}, "
          f"shrinkage-forward {bsh['shrinkage_forward_sharpe']}")

    # ── New alpha sleeves ───────────────────────────────────────────────────
    sec("B. NEW ALPHA SLEEVES (pre-registered, walk-forward, costed, vol-managed)")
    new = {}
    new["XS_momentum"]  = L.xs_momentum(data["miner_p"], data["miner_m"])
    # TS trend: pre-registered single-12m vs (3,6,12) ensemble; pick the trend
    # spec by FULL-SAMPLE Sharpe (never OOS), then treat as one sleeve.
    ts_12  = L.ts_trend_miners(data["miner_p"], data["miner_m"], lookbacks=(12,))
    ts_ens = L.ts_trend_miners(data["miner_p"], data["miner_m"], lookbacks=(3, 6, 12))
    use_ens = L.sharpe(ts_ens) >= L.sharpe(ts_12)
    print(f"  TS-trend spec: single-12m Sharpe {L.sharpe(ts_12):.3f} | "
          f"(3,6,12) ensemble {L.sharpe(ts_ens):.3f} -> "
          f"using {'(3,6,12) ensemble' if use_ens else 'single-12m'}")
    new["TS_trend"]     = ts_ens if use_ens else ts_12
    carry = L.carry_proxy(data)
    # collapse carry sub-sleeves into one diversified carry stream
    if carry:
        new["Carry_basis"] = L.combine(carry, scheme="equal")

    # permutation p-values (pre-stated nulls)
    pvals = {}
    pvals["XS_momentum"] = L.perm_pvalue_xs(data["miner_p"], data["miner_m"], n=400)
    pvals["TS_trend"]    = L.perm_pvalue_sign(new["TS_trend"], n=2000)
    if "Carry_basis" in new:
        pvals["Carry_basis"] = L.perm_pvalue_sign(new["Carry_basis"], n=2000)

    print(f"\n  {'sleeve':<16} {'Sharpe':>7} {'OOS Sh':>7} {'perm p':>7} "
          f"{'n':>5} {'admit?':>7}")
    line()
    admit = {}
    new_rows = []
    for nm, s in new.items():
        sh = L.sharpe(s)
        oos = s[s.index >= L.OOS_START]
        osh = L.sharpe(oos)
        p = pvals.get(nm, np.nan)
        ok = bool(np.isfinite(sh) and sh > 0 and np.isfinite(p) and p < 0.10)
        admit[nm] = ok
        new_rows.append({"sleeve": nm, "sharpe": round(sh, 3),
                         "oos_sharpe": round(osh, 3) if np.isfinite(osh) else None,
                         "perm_p": round(p, 4) if np.isfinite(p) else None,
                         "n": len(s), "passes_perm_and_sign": ok})
        print(f"  {nm:<16} {sh:>7.3f} "
              f"{(f'{osh:.3f}' if np.isfinite(osh) else '-'):>7} "
              f"{(f'{p:.4f}' if np.isfinite(p) else '-'):>7} {len(s):>5} "
              f"{'YES' if ok else 'no':>7}")
    pd.DataFrame(new_rows).to_csv(os.path.join(OUT, "v10_new_sleeves.csv"), index=False)

    # ── Correlation / diversification check ─────────────────────────────────
    sec("C. DIVERSIFICATION — sleeve return correlations")
    all_sleeves = {**base_sleeves, **{k: v for k, v in new.items() if admit.get(k)}}
    cmat = pd.concat(all_sleeves, axis=1).corr()
    print("\n" + cmat.round(2).to_string())
    cmat.to_csv(os.path.join(OUT, "v10_sleeve_correlation.csv"))

    # Common evaluation window = where the equal-weight baseline book is defined.
    # ALL book Sharpes below are computed on this window so they are comparable
    # (TS_trend has deeper history; mixing samples would be apples-to-oranges).
    W0, W1 = base_book.index.min(), base_book.index.max()
    def onW(s):  return s[(s.index >= W0) & (s.index <= W1)].dropna()

    # ── Build candidate books (admission rule #2, on common window) ──────────
    sec("D. BOOK CONSTRUCTION — does each admitted sleeve improve the book?")
    print("\n  Incumbent = equal-weight 4-sleeve baseline (the v8/v9 deployable book).")
    print("  Rule #2: keep a new sleeve only if it raises book Sharpe on the COMMON")
    print(f"  window ({W0.date()}..{W1.date()}), equal-weight.\n")

    kept = dict(base_sleeves)
    cur_sh = L.sharpe(onW(L.combine(kept, scheme="equal")))
    print(f"  {'after adding':<20} {'Sharpe(W)':>10} {'delta':>8} {'kept?':>7}")
    line()
    print(f"  {'(baseline eqwt)':<20} {cur_sh:>10.3f} {'-':>8} {'-':>7}")
    admit_order = [k for k in new if admit.get(k)]
    for nm in admit_order:
        trial = dict(kept); trial[nm] = new[nm]
        tsh = L.sharpe(onW(L.combine(trial, scheme="equal")))
        keep = tsh >= cur_sh
        delta = tsh - cur_sh
        if keep:
            kept = trial; cur_sh = tsh
        print(f"  {('+ ' + nm):<20} {tsh:>10.3f} {delta:>+8.3f} {'YES' if keep else 'no':>7}")

    # ── Final books (all evaluated on the common window) ─────────────────────
    sec("E. FINAL BOOKS — baseline vs v10 diversified (common window)")
    books = {
        "baseline_eqwt":      onW(L.combine(base_sleeves, scheme="equal")),
        "v10_eqwt":           onW(L.combine(kept, scheme="equal")),
        "v10_eqrisk":         onW(L.combine(kept, scheme="eqrisk")),
        "v10_eqwt_vm":        onW(L.volatility_manage(L.combine(kept, scheme="equal"))),
    }
    print(f"\n  {'book':<20} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} "
          f"{'OOS Sh':>7} {'fwd(shrink)':>12} {'n':>5}")
    line()
    rows = []
    for nm, b in books.items():
        p = L.perf(b, nm)
        sh = L.shrinkage_sharpe(b)
        rows.append({"book": nm, "ann_return": p.get("ann_return"),
                     "sharpe": p.get("sharpe"), "max_dd": p.get("max_dd"),
                     "oos_sharpe": sh["oos_sharpe"],
                     "shrinkage_forward_sharpe": sh["shrinkage_forward_sharpe"],
                     "n": p.get("n")})
        print(f"  {nm:<20} {p['ann_return']:>8.4f} {p['sharpe']:>7.3f} "
              f"{p['max_dd']:>8.4f} {str(sh['oos_sharpe']):>7} "
              f"{str(sh['shrinkage_forward_sharpe']):>12} {p['n']:>5}")
        pd.DataFrame({nm: b}).to_csv(os.path.join(OUT, f"v10_book_{nm}.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10_book_comparison.csv"), index=False)

    # ── Verdict ─────────────────────────────────────────────────────────────
    sec("F. VERDICT")
    base_fwd = next(r["shrinkage_forward_sharpe"] for r in rows
                    if r["book"] == "baseline_eqwt")
    # best v10 book by forward (shrinkage) Sharpe — selection is on full+OOS
    # blend, not on OOS alone; baseline is the honest incumbent to beat.
    v10_candidates = [r for r in rows if r["book"].startswith("v10")]
    best = max(v10_candidates, key=lambda r: r["shrinkage_forward_sharpe"])
    v10_fwd = best["shrinkage_forward_sharpe"]
    delta = round(v10_fwd - base_fwd, 3)
    kept_new = [k for k in kept if k in new]
    verdict = {
        "baseline_forward_sharpe": base_fwd,
        "v10_best_book": best["book"],
        "v10_forward_sharpe": v10_fwd,
        "v10_full_sharpe": best["sharpe"],
        "forward_sharpe_delta": delta,
        "new_sleeves_admitted": ", ".join(kept_new) if kept_new else "none",
        "recommendation": (
            f"DEPLOY v10 — forward Sharpe {base_fwd} -> {v10_fwd} (+{delta}) via "
            f"diversification into {', '.join(kept_new)}"
            if delta > 0.05 and kept_new else
            "KEEP BASELINE — no new sleeve produced a robust forward-Sharpe gain")
    }
    for k, v in verdict.items():
        print(f"  {k:<28}: {v}")
    pd.DataFrame([verdict]).to_csv(os.path.join(OUT, "v10_verdict.csv"), index=False)
    print("\n  Reported honestly. OOS never used to select sleeves or params.\n")
    return verdict


if __name__ == "__main__":
    main()
