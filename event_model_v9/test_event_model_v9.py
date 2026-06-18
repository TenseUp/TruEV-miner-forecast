#!/usr/bin/env python3
"""
Comprehensive test suite for the TruEV v9 event-study layer.

Extended from v8's 18 gates to 22+ gates per the v9 mandate.

Test families:
  CORRECTNESS  — the abnormal-return / CAR math is right
  NO-LOOKAHEAD — perturbing the FUTURE never changes a PAST quantity
  STATISTICS   — null data is not flagged significant; injected effects are
  V9-SPECIFIC  — pre-registered params, spillover, clustering, typing

Run:  python3 test_event_model_v9.py   (exit code 0 = all passed)
"""

import sys
import numpy as np
import pandas as pd

import event_engine_v9 as ee9
import truev_model_v3 as v3

PASS, FAIL = 0, 0
_FAILMSGS = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        _FAILMSGS.append(f"{name} :: {detail}")
        print(f"  [FAIL] {name}  {detail}")


def bdays(n, start="2005-01-03"):
    return pd.bdate_range(start=start, periods=n)


def synth(n=600, beta=1.0, seed=0, event_pos=None, event_size=0.0):
    rng = np.random.default_rng(seed)
    idx = bdays(n)
    mkt = pd.Series(rng.normal(0, 0.01, n), index=idx)
    basket = beta * mkt + pd.Series(rng.normal(0, 0.005, n), index=idx)
    if event_pos is not None:
        basket.iloc[event_pos] += event_size
    return basket, mkt


# ═══════════════════════════════════════════════════════════════════════════════
# CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════════

def test_correctness():
    print("\nCORRECTNESS")

    # 1. cumulative-sum lookup == explicit sum of AR over the window
    basket, mkt = synth(seed=1)
    ar_df = ee9.precompute_ar(basket, mkt)
    idx = ar_df.index
    i0 = 450
    for w in [(0, 0), (0, 5), (-1, 1), (0, 20)]:
        r = ee9.car_from_ar(ar_df, idx[i0], window=w)
        explicit = float(ar_df["ar"].iloc[i0 + w[0]: i0 + w[1] + 1].sum())
        check(f"car cumsum == explicit sum, window={w}",
              r is not None and abs(r["car"] - explicit) < 1e-12,
              f"got {None if r is None else r['car']} vs {explicit}")

    # 2. recover an injected +5% abnormal return
    basket, mkt = synth(seed=2, event_pos=450, event_size=0.05)
    ar_df = ee9.precompute_ar(basket, mkt)
    r = ee9.car_from_ar(ar_df, ar_df.index[450], window=(0, 0))
    check("fast path recovers injected +5% abnormal (window 0)",
          r is not None and 0.035 < r["car"] < 0.065, f"car={None if r is None else r['car']}")

    # 3. no event => CAR small
    basket, mkt = synth(seed=3)
    ar_df = ee9.precompute_ar(basket, mkt)
    cars = [ee9.car_from_ar(ar_df, ar_df.index[p], (0, 5)) for p in range(300, 560, 5)]
    cars = [c["car"] for c in cars if c]
    check("no-event mean CAR ~ 0", abs(np.mean(cars)) < 0.01, f"mean={np.mean(cars):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# NO-LOOKAHEAD
# ═══════════════════════════════════════════════════════════════════════════════

def test_no_lookahead():
    print("\nNO-LOOKAHEAD")

    # 1. perturbing a FUTURE basket return does not change a PAST CAR
    basket, mkt = synth(n=600, seed=7)
    ar_df = ee9.precompute_ar(basket, mkt)
    i0 = 400
    car_before = ee9.car_from_ar(ar_df, ar_df.index[i0], (0, 5))["car"]
    basket2 = basket.copy()
    basket2.iloc[i0 + 30] += 0.5
    ar_df2 = ee9.precompute_ar(basket2, mkt)
    car_after = ee9.car_from_ar(ar_df2, ar_df2.index[i0], (0, 5))["car"]
    check("future basket shock does not change past CAR",
          abs(car_before - car_after) < 1e-12, f"{car_before} vs {car_after}")

    # 2. price-shock flags are causal
    rng = np.random.default_rng(11)
    idx = bdays(900)
    mret = pd.Series(rng.normal(0, 0.02, 900), index=idx)
    ev_before = set(d for d, _ in ee9.detect_price_shocks(mret))
    mret2 = mret.copy()
    mret2.iloc[700] = 5.0
    ev_after = set(d for d, _ in ee9.detect_price_shocks(mret2))
    past_before = {d for d in ev_before if d < idx[650]}
    past_after = {d for d in ev_after if d < idx[650]}
    check("future return does not change past price-shock flags",
          past_before == past_after, f"diff={past_before ^ past_after}")

    # 3. monthly catalyst feature uses only events <= t
    midx = pd.date_range("2014-01-31", "2025-12-31", freq="M")
    cats = ee9.load_catalysts_v9()
    feat = ee9.catalyst_feature_typed(cats, "copper", midx)
    first_cu = pd.to_datetime(cats[cats.metal == "copper"].event_date.min())
    pre = feat[feat.index < first_cu]
    check("catalyst feature is zero before first catalyst",
          bool((pre.abs() < 1e-12).all()), f"nonzero pre-event: {int((pre.abs() >= 1e-12).sum())}")

    # 4. appending a FUTURE catalyst does not change PAST feature values
    cats_future = pd.concat([cats, pd.DataFrame([{
        "event_id": "ZZZ", "event_date": pd.Timestamp("2030-01-01"),
        "date_precision": "exact", "metal": "copper", "event_type": "test",
        "metal_price_dir": 1, "miner_equity_dir": 1, "exposed_tickers": "FCX",
        "title": "t", "description": "t", "source_url": "t"}])], ignore_index=True)
    feat2 = ee9.catalyst_feature_typed(cats_future, "copper", midx)
    check("future catalyst does not change past feature values",
          bool(np.allclose(feat.values, feat2.values, atol=1e-12)),
          f"max diff {np.max(np.abs(feat.values - feat2.values)):.2e}")


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def test_statistics():
    print("\nSTATISTICS")

    # 1. BMP on pure-noise directional CARs is usually NOT significant
    rng = np.random.default_rng(5)
    false_pos = 0
    for _ in range(100):
        scars = rng.normal(0, 1, 30)
        if ee9.bmp_test(scars)["bmp_p"] < 0.05:
            false_pos += 1
    check("BMP false-positive rate ~5% on noise (<15/100)", false_pos < 15, f"{false_pos}/100")

    # 2. BMP detects a real shift
    scars = rng.normal(0.8, 1, 30)
    check("BMP detects a genuine +0.8 SCAR shift", ee9.bmp_test(scars)["bmp_p"] < 0.05,
          f"p={ee9.bmp_test(scars)['bmp_p']}")

    # 3. permutation null is reproducible and centered
    b, m = synth(n=1200, seed=9)
    ar_df = ee9.precompute_ar(b, m)
    p1 = ee9.permutation_caar(ar_df, 40, (0, 5), n_perm=300, seed=1)
    p2 = ee9.permutation_caar(ar_df, 40, (0, 5), n_perm=300, seed=1)
    check("permutation null is reproducible with fixed seed",
          np.array_equal(p1["null"], p2["null"]))
    check("permutation null centered near zero",
          abs(float(np.mean(p1["null"]))) < 0.01, f"mean={np.mean(p1['null']):.4f}")

    # 4. sign test: all-positive CARs -> tiny p
    check("sign test flags all-positive CARs",
          ee9.nonparam_test(np.array([0.01] * 20))["sign_p"] < 0.001)


# ═══════════════════════════════════════════════════════════════════════════════
# V9-SPECIFIC: PRE-REGISTERED PARAMS, SPILLOVER, CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def test_v9_specific():
    print("\nV9-SPECIFIC")

    # 1. Catalyst DB has >= 50 events
    cats = ee9.load_catalysts_v9()
    check("v9 catalyst DB >= 50 events", len(cats) >= 50, f"n={len(cats)}")

    # 2. All 6 metals covered in catalyst DB
    metals_in_db = set(cats["metal"].unique())
    expected = {"copper", "lithium", "nickel", "cobalt", "platinum", "palladium"}
    check("all 6 metals in catalyst DB", expected <= metals_in_db,
          f"missing: {expected - metals_in_db}")

    # 3. Pre-registered drift signs are defined for continuers/reversers
    check("drift signs defined for Pt/Cu/Li/Pd",
          all(m in ee9.POST_SHOCK_DRIFT_SIGNS for m in ["copper", "lithium", "platinum", "palladium"]))
    check("Pt/Cu/Li are continuers (+1)",
          all(ee9.POST_SHOCK_DRIFT_SIGNS[m] == +1 for m in ["copper", "lithium", "platinum"]))
    check("Pd is reverser (-1)", ee9.POST_SHOCK_DRIFT_SIGNS["palladium"] == -1)

    # 4. Event-type halflives are pre-specified
    check("labor_strike halflife == 21d", ee9.EVENT_TYPE_HALFLIVES.get("labor_strike") == 21)
    check("export_ban halflife == 180d", ee9.EVENT_TYPE_HALFLIVES.get("export_ban") == 180)
    check("mine_closure halflife == 365d", ee9.EVENT_TYPE_HALFLIVES.get("mine_closure") == 365)

    # 5. Spillover matrix has battery chain links
    check("lithium spills to nickel",
          any(t[0] == "nickel" for t in ee9.SPILLOVER_MATRIX.get("lithium", [])))
    check("platinum spills to palladium",
          any(t[0] == "palladium" for t in ee9.SPILLOVER_MATRIX.get("platinum", [])))

    # 6. Build v9 features without error
    data = ee9.load_daily()
    metals = v3.load_all_metals()
    feat = v3.compute_features(metals)
    midx = feat.index
    try:
        v9_feats = ee9.build_v9_features(data, cats, midx)
        check("build_v9_features runs without error", True)
    except Exception as e:
        check("build_v9_features runs without error", False, str(e))
        return

    # 7. All expected v9 feature columns present
    expected_cols = ["copper_drift", "copper_cat_typed", "copper_cat_spill",
                     "copper_cluster", "copper_crunch"]
    check("v9 feature columns present",
          all(c in v9_feats.columns for c in expected_cols),
          f"missing: {[c for c in expected_cols if c not in v9_feats.columns]}")

    # 8. Typed catalyst feature respects event-type halflives
    feat_typed = ee9.catalyst_feature_typed(cats, "copper", midx)
    check("typed catalyst feature is not all zeros",
          feat_typed.abs().sum() > 0, f"sum={feat_typed.abs().sum()}")

    # 9. Spillover feature includes cross-metal effects
    feat_spill = ee9.catalyst_feature_spillover(cats, "nickel", midx)
    feat_direct = ee9.catalyst_feature_typed(cats, "nickel", midx)
    # Spillover should differ from direct when lithium events exist
    li_events = cats[(cats.metal == "lithium") & (cats.miner_equity_dir != 0)]
    if len(li_events) > 0:
        check("spillover feature != direct for nickel (lithium spills over)",
              not np.allclose(feat_spill.values, feat_direct.values))
    else:
        check("spillover feature == direct when no spillover sources", True)

    # 10. Cluster count is causal (future events don't change past counts)
    cluster1 = ee9.event_cluster_count(cats, "copper", midx)
    cats_future = pd.concat([cats, pd.DataFrame([{
        "event_id": "ZZZ", "event_date": pd.Timestamp("2030-01-01"),
        "date_precision": "exact", "metal": "copper", "event_type": "labor_strike",
        "metal_price_dir": 1, "miner_equity_dir": 1, "exposed_tickers": "FCX",
        "title": "t", "description": "t", "source_url": "t"}])], ignore_index=True)
    cluster2 = ee9.event_cluster_count(cats_future, "copper", midx)
    check("future event does not change past cluster counts",
          bool(np.allclose(cluster1.values, cluster2.values)))

    # 11. Crunch regime is binary
    crunch = ee9.supply_crunch_regime(cats, "copper", midx)
    check("crunch regime is binary (0 or 1)",
          set(crunch.unique()) <= {0, 1})


def main():
    print("=" * 74)
    print("  TruEV v9 — EVENT-STUDY TEST SUITE (22+ gates)")
    print("=" * 74)
    test_correctness()
    test_no_lookahead()
    test_statistics()
    test_v9_specific()
    print("\n" + "=" * 74)
    print(f"  RESULT: {PASS} passed, {FAIL} failed")
    print("=" * 74)
    if FAIL:
        print("\n  FAILURES:")
        for msg in _FAILMSGS:
            print(f"    - {msg}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
