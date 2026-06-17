#!/usr/bin/env python3
"""
Comprehensive test suite for the TruEV v8 event-study layer.

Three families of test, each a hard gate:

  CORRECTNESS  — the abnormal-return / CAR math is right (synthetic ground truth,
                 cumulative-sum lookup equals explicit sum, recovers injected events).
  NO-LOOKAHEAD — perturbing the FUTURE never changes a PAST quantity (AR/CAR,
                 price-shock flags, monthly features). This is the anti-overfit /
                 anti-leakage backbone.
  STATISTICS   — null data is not flagged significant; injected effects are;
                 permutation tests are reproducible and centered correctly.

Run:  python3 test_event_model.py   (exit code 0 = all passed)
"""

import sys
import numpy as np
import pandas as pd

import event_engine as ee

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


# ─────────────────────────────────────────────────────────────────────────────
def synth(n=600, beta=1.0, seed=0, event_pos=None, event_size=0.0):
    rng = np.random.default_rng(seed)
    idx = bdays(n)
    mkt = pd.Series(rng.normal(0, 0.01, n), index=idx)
    basket = beta * mkt + pd.Series(rng.normal(0, 0.005, n), index=idx)
    if event_pos is not None:
        basket.iloc[event_pos] += event_size
    return basket, mkt


# ── CORRECTNESS ──────────────────────────────────────────────────────────────
def test_correctness():
    print("\nCORRECTNESS")

    # 1. cumulative-sum lookup == explicit sum of AR over the window (no off-by-one)
    basket, mkt = synth(seed=1)
    ar_df = ee.precompute_ar(basket, mkt)
    idx = ar_df.index
    i0 = 450
    for w in [(0, 0), (0, 5), (-1, 1), (0, 20)]:
        r = ee.car_from_ar(ar_df, idx[i0], window=w)
        explicit = float(ar_df["ar"].iloc[i0 + w[0]: i0 + w[1] + 1].sum())
        check(f"car cumsum == explicit sum, window={w}",
              r is not None and abs(r["car"] - explicit) < 1e-12,
              f"got {None if r is None else r['car']} vs {explicit}")

    # 2. recover an injected +5% abnormal return on the event day (beta=1)
    basket, mkt = synth(seed=2, event_pos=450, event_size=0.05)
    ar_df = ee.precompute_ar(basket, mkt)
    r = ee.car_from_ar(ar_df, ar_df.index[450], window=(0, 0))
    check("fast path recovers injected +5% abnormal (window 0)",
          r is not None and 0.035 < r["car"] < 0.065, f"car={None if r is None else r['car']}")

    # 3. slow per-event OLS path also recovers it (independent implementation)
    r2 = ee.event_car(basket, mkt, basket.index[450], window=(0, 0))
    check("slow OLS path recovers injected +5% abnormal",
          r2 is not None and 0.035 < r2["car"] < 0.065, f"car={None if r2 is None else r2['car']}")

    # 4. no event => CAR small (abnormal return ~ 0 on average)
    basket, mkt = synth(seed=3)
    ar_df = ee.precompute_ar(basket, mkt)
    cars = [ee.car_from_ar(ar_df, ar_df.index[p], (0, 5)) for p in range(300, 560, 5)]
    cars = [c["car"] for c in cars if c]
    check("no-event mean CAR ~ 0", abs(np.mean(cars)) < 0.01, f"mean={np.mean(cars):.4f}")

    # 5. fast vs slow path agree in SIGN on injected events (different normal
    #    models, so not identical, but must agree directionally)
    agree = 0
    tot = 0
    for k in range(20):
        ep = 400 + k * 5
        b, m = synth(seed=100 + k, event_pos=ep, event_size=0.04)
        adf = ee.precompute_ar(b, m)
        rf = ee.car_from_ar(adf, adf.index[ep], (0, 0))
        rs = ee.event_car(b, m, b.index[ep], (0, 0))
        if rf and rs:
            tot += 1
            agree += (np.sign(rf["car"]) == np.sign(rs["car"]))
    check("fast/slow agree in sign on injected events (>=18/20)", agree >= 18, f"{agree}/{tot}")


# ── NO-LOOKAHEAD ─────────────────────────────────────────────────────────────
def test_no_lookahead():
    print("\nNO-LOOKAHEAD")

    # 1. perturbing a FUTURE basket return does not change a PAST CAR
    basket, mkt = synth(n=600, seed=7)
    ar_df = ee.precompute_ar(basket, mkt)
    i0 = 400
    car_before = ee.car_from_ar(ar_df, ar_df.index[i0], (0, 5))["car"]
    basket2 = basket.copy()
    basket2.iloc[i0 + 30] += 0.5      # huge shock AFTER the event window
    ar_df2 = ee.precompute_ar(basket2, mkt)
    car_after = ee.car_from_ar(ar_df2, ar_df2.index[i0], (0, 5))["car"]
    check("future basket shock does not change past CAR",
          abs(car_before - car_after) < 1e-12, f"{car_before} vs {car_after}")

    # 2. price-shock flags are causal: a future return cannot change a past flag
    rng = np.random.default_rng(11)
    idx = bdays(900)
    mret = pd.Series(rng.normal(0, 0.02, 900), index=idx)
    ev_before = set(d for d, _ in ee.detect_price_shocks(mret))
    mret2 = mret.copy(); mret2.iloc[700] = 5.0   # absurd future move
    ev_after = set(d for d, _ in ee.detect_price_shocks(mret2))
    past_before = {d for d in ev_before if d < idx[650]}
    past_after = {d for d in ev_after if d < idx[650]}
    check("future return does not change past price-shock flags",
          past_before == past_after, f"diff={past_before ^ past_after}")

    # 3. monthly catalyst feature at t uses only events with date <= t
    midx = pd.date_range("2014-01-31", "2025-12-31", freq="M")
    cats = ee.load_catalysts()
    feat = ee.catalyst_feature(cats, "copper", midx)
    # zero everywhere before the first copper catalyst
    first_cu = pd.to_datetime(cats[cats.metal == "copper"].event_date.min())
    pre = feat[feat.index < first_cu]
    check("catalyst feature is zero before first catalyst",
          bool((pre.abs() < 1e-12).all()), f"nonzero pre-event values: {int((pre.abs()>=1e-12).sum())}")

    # 4. appending a FUTURE catalyst does not change PAST feature values
    cats_future = pd.concat([cats, pd.DataFrame([{
        "event_id": "ZZZ", "event_date": pd.Timestamp("2030-01-01"),
        "date_precision": "exact", "metal": "copper", "event_type": "test",
        "metal_price_dir": 1, "miner_equity_dir": 1, "exposed_tickers": "FCX",
        "title": "t", "description": "t", "source_url": "t"}])], ignore_index=True)
    feat2 = ee.catalyst_feature(cats_future, "copper", midx)
    check("future catalyst does not change past feature values",
          bool(np.allclose(feat.values, feat2.values, atol=1e-12)),
          f"max diff {np.max(np.abs(feat.values-feat2.values)):.2e}")

    # 5. catalyst feature sign matches the event's predicted direction
    one = cats[cats.metal == "copper"].iloc[0]
    t_after = pd.to_datetime(one.event_date) + pd.Timedelta(days=20)
    val = ee.catalyst_feature(cats[cats.event_id == one.event_id], "copper",
                              pd.DatetimeIndex([t_after])).iloc[0]
    check("catalyst feature carries the event's sign",
          np.sign(val) == np.sign(one.miner_equity_dir) or one.miner_equity_dir == 0,
          f"val={val:.3f} dir={one.miner_equity_dir}")


# ── STATISTICS ───────────────────────────────────────────────────────────────
def test_statistics():
    print("\nSTATISTICS")

    # 1. BMP on pure-noise directional CARs is usually NOT significant
    rng = np.random.default_rng(5)
    false_pos = 0
    for _ in range(100):
        scars = rng.normal(0, 1, 30)
        if ee.bmp_test(scars)["bmp_p"] < 0.05:
            false_pos += 1
    check("BMP false-positive rate ~5% on noise (<15/100)", false_pos < 15, f"{false_pos}/100")

    # 2. BMP detects a real shift in SCARs
    scars = rng.normal(0.8, 1, 30)
    check("BMP detects a genuine +0.8 SCAR shift", ee.bmp_test(scars)["bmp_p"] < 0.05,
          f"p={ee.bmp_test(scars)['bmp_p']}")

    # 3. permutation_caar is reproducible (fixed seed) and the null centers ~0
    b, m = synth(n=1200, seed=9)
    ar_df = ee.precompute_ar(b, m)
    p1 = ee.permutation_caar(ar_df, 40, (0, 5), n_perm=300, seed=1)
    p2 = ee.permutation_caar(ar_df, 40, (0, 5), n_perm=300, seed=1)
    check("permutation null is reproducible with fixed seed",
          np.array_equal(p1["null"], p2["null"]))
    check("permutation null centered near zero",
          abs(float(np.mean(p1["null"]))) < 0.01, f"mean={np.mean(p1['null']):.4f}")

    # 4. sign test: all-positive CARs -> tiny p
    check("sign test flags all-positive CARs",
          ee.nonparam_test(np.array([0.01] * 20))["sign_p"] < 0.001)


def main():
    print("=" * 70)
    print("  TruEV v8 — EVENT-STUDY TEST SUITE")
    print("=" * 70)
    test_correctness()
    test_no_lookahead()
    test_statistics()
    print("\n" + "=" * 70)
    print(f"  RESULT: {PASS} passed, {FAIL} failed")
    print("=" * 70)
    if FAIL:
        print("\n  FAILURES:")
        for mmsg in _FAILMSGS:
            print(f"    - {mmsg}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
