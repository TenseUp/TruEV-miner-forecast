#!/usr/bin/env python3
"""v10 Monte Carlo — block-bootstrap forward-year distribution, baseline vs v10 book.

Uses the full-history monthly return series of each book (not the 23-month OOS
window) so the risk picture is forward-looking, consistent with the shrinkage
Sharpe. 10,000 paths, 12-month blocks of 3 months to preserve autocorrelation.
"""
import os
import numpy as np
import pandas as pd
import v10_lib as L

OUT = L.OUT_DIR
N_PATHS = 10_000
BLOCK = 3
HORIZON = 12


def block_bootstrap(r, seed):
    rng = np.random.default_rng(seed)
    r = r.dropna().values
    n = len(r)
    out = np.empty(N_PATHS)
    n_blocks = int(np.ceil(HORIZON / BLOCK))
    for p in range(N_PATHS):
        path = []
        for _ in range(n_blocks):
            start = rng.integers(0, n - BLOCK)
            path.extend(r[start:start + BLOCK])
        path = np.array(path[:HORIZON])
        out[p] = np.prod(1 + path) - 1
    return out


def main():
    books = {}
    specs = [("v10_book_baseline_eqwt", "baseline_eqwt"),
             ("v10_book_v10_eqwt", "v10_eqwt"),
             ("v10_book_v10_eqwt_vm", "v10_eqwt_vm"),
             ("v10c_book_v10c_eqwt", "v10c_eqwt"),
             ("v10c_book_v10c_eqwt_vm", "v10c_eqwt_vm")]
    for fname, nm in specs:
        f = os.path.join(OUT, f"{fname}.csv")
        if os.path.exists(f):
            books[nm] = pd.read_csv(f, index_col=0).iloc[:, 0]
    if not books:
        print("No book CSVs found — run truev_model_v10.py first.")
        return

    print(f"\n  Monte Carlo: {N_PATHS:,} paths, {BLOCK}-month blocks, {HORIZON}-month horizon\n")
    print(f"  {'book':<20} {'Exp 1y':>8} {'5%':>8} {'95%':>8} {'P(loss)':>8} {'Sharpe':>7}")
    print("  " + "-" * 64)
    rows = []
    for i, (nm, s) in enumerate(books.items()):
        dist = block_bootstrap(s, seed=42 + i)
        exp = np.mean(dist); p5, p95 = np.percentile(dist, [5, 95])
        ploss = float(np.mean(dist < 0))
        sh = L.sharpe(s)
        rows.append({"book": nm, "exp_1y": round(exp, 4), "p5": round(p5, 4),
                     "p95": round(p95, 4), "p_loss": round(ploss, 3),
                     "sharpe": round(sh, 3)})
        print(f"  {nm:<20} {exp:>8.4f} {p5:>8.4f} {p95:>8.4f} "
              f"{ploss:>8.2f} {sh:>7.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v10_montecarlo.csv"), index=False)
    print()


if __name__ == "__main__":
    main()
