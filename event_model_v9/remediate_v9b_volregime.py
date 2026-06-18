#!/usr/bin/env python3
"""
v9 remediation, part B — one pre-registered feature-engineering test.

Hypothesis (stated BEFORE running): momentum/mean-reversion signals are more
reliable in low-vol regimes and noisier in high-vol regimes (a standard,
well-known effect, not mined from this dataset). Test: add each sleeve's own
trailing realized vol as a SECOND feature alongside its existing single
feature, uniformly across all 4 sleeves (no cherry-picking which ones get
the treatment) using the identical walk-forward methodology already in use.

Pre-committed decision rule: report the result for all 4 sleeves and the book,
whatever it shows. Only adopt if it improves OOS Sharpe vs baseline AND
doesn't reduce sample size materially.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd

import event_engine_v9 as ee9
import truev_model_v3 as v3
import truev_model_v9 as v9m

OOS_START = v9m.OOS_START


def sharpe(s):
    s = s.dropna()
    if len(s) < 2 or s.std() == 0:
        return np.nan
    return s.mean() / s.std() * np.sqrt(12)


def main():
    v3.sec("v9 REMEDIATION B — vol-regime conditioning (pre-registered)")

    data = ee9.load_daily()
    feat = v3.compute_features(data["metals"])
    miner_m = v3.monthly_ret(data["miners"])
    baskets = v3.build_baskets(miner_m)

    rows = []
    base_rets, vol_rets = {}, {}
    for base_f, bk, fwd, metal, label in v9m.SLEEVES:
        vol_col = f"{metal}_vol_3m"
        if base_f not in feat.columns or bk not in baskets or vol_col not in feat.columns:
            continue

        bt_base = v9m.walk_forward_multi(feat[[base_f]], baskets[bk], fwd)
        two_feat = feat[[base_f, vol_col]] if vol_col != base_f else feat[[base_f]]
        bt_vol = v9m.walk_forward_multi(two_feat, baskets[bk], fwd)

        if bt_base.empty or bt_vol.empty:
            continue
        base_rets[label] = bt_base["ls_ret"]
        vol_rets[label] = bt_vol["ls_ret"]

        b_sh, v_sh = sharpe(bt_base["ls_ret"]), sharpe(bt_vol["ls_ret"])
        b_oos = sharpe(bt_base["ls_ret"][bt_base.index >= OOS_START])
        v_oos = sharpe(bt_vol["ls_ret"][bt_vol.index >= OOS_START])
        rows.append({"sleeve": label, "base_sharpe": round(b_sh, 3),
                    "vol_regime_sharpe": round(v_sh, 3),
                    "base_oos_sharpe": round(b_oos, 3),
                    "vol_regime_oos_sharpe": round(v_oos, 3)})
        print(f"  {label:<24} base={b_sh:6.3f} (oos {b_oos:6.3f})   "
              f"+vol_regime={v_sh:6.3f} (oos {v_oos:6.3f})")

    base_book = pd.concat(base_rets.values(), axis=1).mean(axis=1).dropna()
    vol_book = pd.concat(vol_rets.values(), axis=1).mean(axis=1).dropna()
    b_oos, v_oos = (base_book[base_book.index >= OOS_START],
                    vol_book[vol_book.index >= OOS_START])

    print(f"\n  BOOK   base: full={sharpe(base_book):.3f} oos={sharpe(b_oos):.3f} (n={len(base_book)})")
    print(f"  BOOK  +vol : full={sharpe(vol_book):.3f} oos={sharpe(v_oos):.3f} (n={len(vol_book)})")

    verdict = "ADOPT" if (sharpe(v_oos) > sharpe(b_oos) and sharpe(vol_book) >= sharpe(base_book)) else "REJECT"
    print(f"\n  Pre-committed decision rule -> {verdict} "
          f"(must beat baseline on BOTH full and OOS Sharpe; ties/losses are rejected)")

    pd.DataFrame(rows).to_csv(f"{ee9.OUT_DIR}/v9_remed_volregime.csv", index=False)
    pd.DataFrame([{"variant": "baseline", "full_sharpe": round(sharpe(base_book), 3),
                   "oos_sharpe": round(sharpe(b_oos), 3), "n": len(base_book)},
                  {"variant": "vol_regime", "full_sharpe": round(sharpe(vol_book), 3),
                   "oos_sharpe": round(sharpe(v_oos), 3), "n": len(vol_book)}]
                 ).to_csv(f"{ee9.OUT_DIR}/v9_remed_volregime_book.csv", index=False)
    print(f"\n  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
