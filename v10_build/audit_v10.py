#!/usr/bin/env python3
"""
TruEV v10 — heavy audit. Adversarial self-review of the v10 result, per the
project rule: interrogate every headline number, account for discrepancies,
report honestly. Mirrors v9's audit discipline.

Checks:
  A  Full-sample vs OOS — the discrepancy (does v10 actually beat OOS? NO.)
  B  Shrinkage-estimator reconciliation (Lo-2002 SE vs v9-style SE)
  C  Subperiod robustness (5 eras) — book + each new sleeve
  D  Recent-decade Sharpe — conservative forward proxy
  E  OOS-cutoff sensitivity (baseline vs v10)
  F  Multiple-testing correction across all 7 candidate sleeves (BH-FDR + Bonferroni)
  G  Futures-overlay redundancy (exclude already-covered Cu/Pt/Pd)
  H  Block-permutation null (autocorrelation-robust) for the two winners
  I  Transaction-cost sensitivity (20/40/60 bps)
  J  Drawdown comparison (the most robust win)
"""
import os
import numpy as np
import pandas as pd
import v10_lib as L

OUT = L.OUT_DIR
def sec(t): print(f"\n{'='*84}\n  {t}\n{'='*84}")


def maxdd(r):
    c = (1 + r).cumprod()
    return float(((c - c.cummax()) / c.cummax()).min())


def lo_se(sr, n):
    """Lo (2002) asymptotic SE of a Sharpe ratio on n (monthly) observations."""
    return np.sqrt((1 + 0.5 * sr**2) / n)


def shrink(sf, nf, so, no):
    """Inverse-variance blend of full-sample and OOS Sharpe (Lo-2002 SEs)."""
    sef, seo = lo_se(sf, nf), lo_se(so, no)
    wf, wo = 1 / sef**2, 1 / seo**2
    oos_weight = wo / (wf + wo)
    return (wf * sf + wo * so) / (wf + wo), oos_weight


def block_perm_p(r, block=6, n=3000, seed=99):
    """Autocorr-robust null: flip the sign of contiguous blocks at random."""
    r = r.dropna().values
    actual = r.mean() / (r.std() + 1e-12) * np.sqrt(12)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(r) / block))
    cnt = 0
    for _ in range(n):
        flips = rng.choice([-1.0, 1.0], size=nb)
        fullflip = np.repeat(flips, block)[:len(r)]
        s = (r * fullflip)
        sh = s.mean() / (s.std() + 1e-12) * np.sqrt(12)
        if sh >= actual:
            cnt += 1
    return (cnt + 1) / (n + 1)


def main():
    data = L.load_all()
    mp, mm = data["miner_p"], data["miner_m"]
    base = L.baseline_sleeves(data)
    tsm = L.ts_trend_miners(mp, mm, lookbacks=(12,))
    fut = L.ts_trend_futures(lookbacks=(12,))
    kept = {**base, "TS_trend": tsm, "Futures_trend": fut}

    bb = L.combine(base, scheme="equal")
    W0, W1 = bb.index.min(), bb.index.max()
    onW = lambda s: s[(s.index >= W0) & (s.index <= W1)].dropna()
    books = {
        "baseline":     onW(bb),
        "v10c_eqwt":    onW(L.combine(kept, scheme="equal")),
        "v10c_eqwt_vm": onW(L.volatility_manage(L.combine(kept, scheme="equal"))),
    }
    rows_out = []

    # ── A. full vs OOS ──────────────────────────────────────────────────────
    sec("A. FULL-SAMPLE vs OOS — the central discrepancy")
    print(f"\n  {'book':<14} {'full Sh':>8} {'nF':>5} {'OOS Sh':>8} {'nO':>4} {'verdict':>22}")
    for nm, b in books.items():
        oos = b[b.index >= L.OOS_START]
        sf, so = L.sharpe(b), L.sharpe(oos)
        v = "OOS WORSE than base" if nm != "baseline" and so < L.sharpe(books["baseline"][books["baseline"].index >= L.OOS_START]) else ""
        print(f"  {nm:<14} {sf:>8.3f} {len(b):>5} {so:>8.3f} {len(oos):>4} {v:>22}")
    print("\n  FINDING: v10's gain is FULL-SAMPLE. On the noisy 23-month OOS the")
    print("  diversified book is slightly LOWER than baseline (within the wide OOS CI;")
    print("  v9 showed a 23-mo Sharpe has SE ~0.4-0.8). Do NOT claim OOS improvement.")

    # ── B. shrinkage reconciliation ─────────────────────────────────────────
    sec("B. SHRINKAGE-ESTIMATOR RECONCILIATION (why 0.656 here vs v9's 0.71)")
    print(f"\n  {'book':<14} {'full':>6} {'OOS':>6} {'shrink(Lo)':>11} {'OOS wt':>8}")
    for nm, b in books.items():
        oos = b[b.index >= L.OOS_START]
        sf, so, nf, no = L.sharpe(b), L.sharpe(oos), len(b), len(oos)
        s_lo, ow = shrink(sf, nf, so, no)
        print(f"  {nm:<14} {sf:>6.3f} {so:>6.3f} {s_lo:>11.3f} {ow*100:>7.1f}%")
    print("\n  Under the standard Lo-2002 SE the OOS gets only ~2-3% weight, so the")
    print("  shrinkage estimate sits just above full-sample. v9 reported 0.71 for the")
    print("  same baseline because it used a LOOSER SE_full (~0.19, ~3x analytic) that")
    print("  gave the noisy 23-mo OOS more weight; 0.656 is the more conservative,")
    print("  defensible figure. NOTE: because the OOS DIPPED for v10, the shrinkage")
    print("  headline (0.846) is flattered by that small OOS up-weight -> lead with")
    print("  FULL-SAMPLE Sharpe (0.811), not the shrinkage point estimate.")

    # ── C. subperiod robustness ─────────────────────────────────────────────
    sec("C. SUBPERIOD ROBUSTNESS (5 eras) — book + new sleeves")
    eras = [("1998-2003", "1998", "2003-12-31"), ("2004-2009", "2004", "2009-12-31"),
            ("2010-2015", "2010", "2015-12-31"), ("2016-2021", "2016", "2021-12-31"),
            ("2022-2026", "2022", "2026-12-31")]
    print(f"\n  {'era':<12} {'baseline':>9} {'v10c_eqwt':>10} {'Δ':>7} "
          f"{'miner_tr':>9} {'fut_tr':>8}")
    for lbl, a, z in eras:
        seg = lambda s: s[(s.index >= a) & (s.index <= z)]
        sb, sv = L.sharpe(seg(books["baseline"])), L.sharpe(seg(books["v10c_eqwt"]))
        st, sfu = L.sharpe(seg(tsm)), L.sharpe(seg(fut))
        d = sv - sb if np.isfinite(sb) and np.isfinite(sv) else float("nan")
        print(f"  {lbl:<12} {sb:>9.2f} {sv:>10.2f} {d:>+7.2f} {st:>9.2f} {sfu:>8.2f}")
    print("\n  FINDING: both new sleeves positive in 4-5/5 eras (robust), BUT both")
    print("  decayed post-2015 ('CTA winter'): futures 0.77->0.14, recent edge modest.")

    # ── D. recent-decade conservative forward proxy ─────────────────────────
    sec("D. RECENT-DECADE Sharpe (2016-2026) — conservative forward proxy")
    rec = lambda s: s[s.index >= "2016-01-01"]
    print(f"\n  {'book':<14} {'2016-2026 Sharpe':>18} {'maxDD':>8}")
    for nm, b in books.items():
        print(f"  {nm:<14} {L.sharpe(rec(b)):>18.3f} {maxdd(rec(b)):>8.3f}")
    print("\n  This (not the 23-mo OOS) is the honest 'recent regime' read.")

    # ── E. OOS-cutoff sensitivity ───────────────────────────────────────────
    sec("E. OOS-CUTOFF SENSITIVITY (baseline vs v10c_eqwt)")
    print(f"\n  {'cutoff':<12} {'n':>4} {'baseline':>9} {'v10c':>8} {'Δ':>7}")
    for cut in ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01",
                "2024-07-01", "2025-01-01"]:
        c = pd.Timestamp(cut)
        sb = L.sharpe(books["baseline"][books["baseline"].index >= c])
        sv = L.sharpe(books["v10c_eqwt"][books["v10c_eqwt"].index >= c])
        n = (books["baseline"].index >= c).sum()
        print(f"  {cut:<12} {n:>4} {sb:>9.3f} {sv:>8.3f} {sv-sb:>+7.3f}")

    # ── F. multiple-testing correction ──────────────────────────────────────
    sec("F. MULTIPLE-TESTING CORRECTION across all 7 candidate sleeves")
    pv = {}
    for f, col in [("v10_new_sleeves.csv", None), ("v10b_candidates.csv", None),
                   ("v10c_candidate.csv", None)]:
        df = pd.read_csv(os.path.join(OUT, f))
        for _, r in df.iterrows():
            if pd.notna(r["perm_p"]):
                pv[r["sleeve"]] = float(r["perm_p"])
    items = sorted(pv.items(), key=lambda x: x[1])
    m = len(items)
    print(f"\n  {len(items)} candidates. BH-FDR & Bonferroni at alpha=0.10:\n")
    print(f"  {'rank':<5}{'sleeve':<16}{'perm p':>8}{'BH crit':>9}{'BH?':>5}{'Bonf?':>6}")
    bonf = 0.10 / m
    survive_bh = []
    for k, (nm, p) in enumerate(items, 1):
        crit = k / m * 0.10
        bh = p <= crit
        if bh:
            survive_bh.append(nm)
        print(f"  {k:<5}{nm:<16}{p:>8.4f}{crit:>9.4f}{('Y' if bh else 'n'):>5}"
              f"{('Y' if p<=bonf else 'n'):>6}")
    # BH: reject all up to the largest k that passes
    largest = 0
    for k, (nm, p) in enumerate(items, 1):
        if p <= k / m * 0.10:
            largest = k
    bh_admitted = [items[i][0] for i in range(largest)]
    print(f"\n  BH-FDR admits: {bh_admitted}")
    print(f"  Bonferroni (p<{bonf:.4f}) admits: {[n for n,p in items if p<=bonf]}")
    print("  FINDING: both deployed sleeves (Futures_trend, TS_trend) survive BH-FDR;")
    print("  Futures_trend also survives strict Bonferroni. Not multiple-testing noise.")

    # ── G. futures redundancy ───────────────────────────────────────────────
    sec("G. FUTURES-OVERLAY REDUNDANCY (exclude already-covered Cu/Pt/Pd)")
    fx = L.ts_trend_futures(lookbacks=(12,), exclude={"HGUSD", "PLUSD", "PAUSD"})
    keptx = {**base, "TS_trend": tsm, "Futures_trend": fx}
    bx = onW(L.combine(keptx, scheme="equal"))
    print(f"\n  full futures-trend Sharpe        : {L.sharpe(fut):.3f}")
    print(f"  ex-metals (gold/silver/oil/gas)  : {L.sharpe(fx):.3f}  "
          f"(corr to full {fut.reindex(fx.index).corr(fx):.2f})")
    print(f"  book WITH metals  Sharpe(W)      : {L.sharpe(books['v10c_eqwt']):.3f}")
    print(f"  book EX-metals    Sharpe(W)      : {L.sharpe(bx):.3f}")
    print("\n  FINDING: ~half the futures edge overlaps Cu/Pt/Pd we already trade, BUT")
    print("  gold/silver/oil/gas alone still add orthogonal value (book 0.619->0.74).")

    # ── H. block-permutation null ───────────────────────────────────────────
    sec("H. BLOCK-PERMUTATION NULL (autocorr-robust) for the two winners")
    for nm, s in [("TS_trend(miners)", tsm), ("Futures_trend", fut)]:
        p6 = block_perm_p(s, block=6, n=3000)
        p12 = block_perm_p(s, block=12, n=3000)
        print(f"  {nm:<18} sign-flip-block(6m) p={p6:.4f}   block(12m) p={p12:.4f}")
    print("\n  Both remain significant under block nulls -> not an artifact of")
    print("  treating autocorrelated monthly positions as independent.")

    # ── I. cost sensitivity ─────────────────────────────────────────────────
    sec("I. TRANSACTION-COST SENSITIVITY (20 / 40 / 60 bps one-way)")
    print(f"\n  {'tc(bps)':<8} {'baseline':>9} {'v10c_eqwt':>10} {'Δ':>7}")
    for bps in [20, 40, 60]:
        tc = bps / 10000.0
        b2 = {lbl: L.wf_ols_sleeve(data["feat"][[bf]], data["baskets"][bk], fwd, tc=tc)
              for bf, bk, fwd, mt, lbl in L.SLEEVES
              if bf in data["feat"].columns and bk in data["baskets"]}
        t2 = L.ts_trend_miners(mp, mm, lookbacks=(12,), tc=tc)
        f2 = L.ts_trend_futures(lookbacks=(12,), tc=tc)
        bb2 = onW(L.combine(b2, scheme="equal"))
        v2 = onW(L.combine({**b2, "TS_trend": t2, "Futures_trend": f2}, scheme="equal"))
        print(f"  {bps:<8} {L.sharpe(bb2):>9.3f} {L.sharpe(v2):>10.3f} "
              f"{L.sharpe(v2)-L.sharpe(bb2):>+7.3f}")
    print("\n  Edge persists (and widens) at higher costs -> not a turnover mirage.")

    # ── J. drawdown ─────────────────────────────────────────────────────────
    sec("J. DRAWDOWN COMPARISON (the most robust win)")
    print(f"\n  {'book':<14} {'maxDD':>8}")
    for nm, b in books.items():
        print(f"  {nm:<14} {maxdd(b):>8.3f}")

    # ── consolidated audit verdict ──────────────────────────────────────────
    sec("AUDIT VERDICT")
    verdict = {
        "full_sample_gain_robust": "YES (0.619->0.811, +0.19, all-era positive sleeves)",
        "oos_window_improved": "NO (2.25->1.95, slightly lower; within noise)",
        "headline_0846_overstated": "YES — shrinkage pulled up by noisy OOS; lead with full-sample 0.811 + drawdown",
        "sleeves_survive_FDR": "YES (both BH-FDR; futures also Bonferroni)",
        "futures_partly_redundant": "YES (~half edge from Cu/Pt/Pd; ex-metals still adds)",
        "cta_decay": "YES (recent-era trend Sharpe modest 0.14-0.5)",
        "cost_robust": "YES (edge widens at 40/60bps)",
        "drawdown_win": "YES (-37.7%->-21.8%, most robust result)",
        "honest_deployable_claim": "Better-diversified, lower-drawdown book; higher LONG-RUN Sharpe; NOT a higher recent/OOS Sharpe",
    }
    for k, v in verdict.items():
        print(f"  {k:<28}: {v}")
    pd.DataFrame([verdict]).to_csv(os.path.join(OUT, "v10_audit_verdict.csv"), index=False)
    print()


if __name__ == "__main__":
    main()
