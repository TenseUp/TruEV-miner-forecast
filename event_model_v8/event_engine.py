#!/usr/bin/env python3
"""
TruEV Event-Study Engine (v8)

The statistical core for integrating event studies into the miner-signal model.
Two event sources feed it:

  1. CATALYSTS  — 38 curated exogenous supply/demand shocks (export bans, mine
     outages, strikes, market halts, ...) from ../event_studies/catalyst_events.csv.
     Clean causal read, but sparse (2014-2025).

  2. PRICE SHOCKS — trailing-quantile daily metal moves over the FULL ~30-year
     history. Hundreds of events => statistical power. Endogenous, so used as a
     big-data robustness/feature base, not an alpha claim on its own.

Everything here is built to be NO-LOOKAHEAD and reproducible:
  * Market-model abnormal returns use an estimation window strictly BEFORE the
    event window (gap-separated).
  * Price-shock detection uses a trailing rolling quantile, shift(1) lagged.
  * Monthly features at month-end t use only events/data with date <= t.

Test statistics: BMP (standardized cross-sectional, robust to event-induced
variance), a non-parametric sign + Wilcoxon read, and a date-reshuffle
permutation test (the key placebo / overfit guard).

This module computes; it makes no trading decisions. See truev_model_v8.py.
"""

import os
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# reuse the validated v3 data plumbing
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
# truev_model_v3/v5 may live in the parent dir (dev layout) or in PARENT/scripts
# (the TruEV-miner-forecast repo layout). Search both so this runs in either.
for _cand in (PARENT, os.path.join(PARENT, "scripts")):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)
import truev_model_v3 as v3  # noqa: E402

CATALYST_CSV = os.path.join(PARENT, "event_studies", "catalyst_events.csv")
OUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# metal -> exposed basket used for event reactions (pure-play where available)
METAL_BASKET = {
    "copper":    "copper_pure",
    "lithium":   "lithium",
    "nickel":    "nickel",
    "cobalt":    "cobalt",
    "platinum":  "pgm",
    "palladium": "pgm",
}

# Event-study windows (trading days relative to event day t0)
WINDOWS = {"pre": (-1, 1), "short": (0, 5), "drift": (0, 20)}

# Market-model estimation window (trading days), gap before event window
EST_WIN = 250
EST_GAP = 10
MIN_EST = 120

HALFLIFE_DAYS = 63   # ~3 months; fixed a priori (NOT tuned on performance)


# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_daily():
    """Daily returns: per-metal, per-basket, and SPY market factor.

    SPY is the normal-return factor: subtracting the broad market leaves the
    metal-specific move in the abnormal return (we do NOT put the metal or the
    miner ETF in the normal model, which would remove the very effect studied)."""
    metals = v3.load_all_metals()
    miners = v3.load_all_miners()
    spy = v3.load_etf("SPY")

    metal_ret = metals.pct_change()
    miner_ret = miners.pct_change()
    spy_ret = spy.pct_change().rename("SPY")

    # daily baskets (equal-weight across live members)
    baskets = {}
    for name, members in v3.BASKET_MEMBERS.items():
        live = [m for m in members if m in miner_ret.columns]
        if live:
            baskets[name] = miner_ret[live].mean(axis=1).rename(name)
    # precompute causal AR series once for every basket used in event reactions
    ar_cache = {}
    for bn in set(METAL_BASKET.values()):
        if bn in baskets:
            ar_cache[bn] = precompute_ar(baskets[bn], spy_ret)

    return {"metal_ret": metal_ret, "miner_ret": miner_ret,
            "spy_ret": spy_ret, "baskets": baskets, "ar": ar_cache,
            "metals": metals, "miners": miners}


def load_catalysts():
    df = pd.read_csv(CATALYST_CSV, parse_dates=["event_date"])
    return df.sort_values("event_date").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# ABNORMAL RETURNS (market model, no look-ahead)
# ─────────────────────────────────────────────────────────────────────────────

def _pos_leq(index: pd.DatetimeIndex, date) -> int:
    """Integer position of the last index entry <= date (-1 if none)."""
    return int(index.searchsorted(pd.Timestamp(date), side="right") - 1)


def event_car(basket_ret: pd.Series, mkt_ret: pd.Series, date,
              window=(0, 5), est=EST_WIN, gap=EST_GAP, min_est=MIN_EST):
    """Cumulative abnormal return for one event.

    Estimation window [i0-gap-est, i0-gap] (strictly before the event window)
    fits basket_ret ~ alpha + beta*mkt_ret. AR_t = basket_ret_t - (alpha+beta*mkt_t)
    over the event window; CAR = sum(AR). Returns standardized CAR too (Patell/BMP
    building block). All windows are position-based to dodge holiday gaps."""
    idx = basket_ret.index
    i0 = _pos_leq(idx, date)
    if i0 < 0:
        return None

    est_hi = i0 - gap
    est_lo = est_hi - est
    if est_hi <= 0:
        return None
    est_lo = max(est_lo, 0)
    br = basket_ret.iloc[est_lo:est_hi]
    mr = mkt_ret.reindex(br.index)
    d = pd.concat([br.rename("b"), mr.rename("m")], axis=1).dropna()
    if len(d) < min_est:
        return None
    X = sm.add_constant(d["m"].values)
    res = sm.OLS(d["b"].values, X).fit()
    alpha, beta = float(res.params[0]), float(res.params[1])
    resid_std = float(np.std(res.resid, ddof=2))
    if resid_std <= 0 or np.isnan(resid_std):
        return None

    ev_lo, ev_hi = i0 + window[0], i0 + window[1]
    if ev_hi >= len(idx) or ev_lo < 0:
        return None
    ars = []
    for j in range(ev_lo, ev_hi + 1):
        bj, mj = basket_ret.iloc[j], mkt_ret.reindex([idx[j]]).iloc[0]
        if np.isnan(bj) or np.isnan(mj):
            continue
        ars.append(bj - (alpha + beta * mj))
    if not ars:
        return None
    L = len(ars)
    car = float(np.sum(ars))
    scar = car / (resid_std * np.sqrt(L))   # standardized CAR
    return {"car": car, "scar": scar, "L": L, "n_est": len(d),
            "alpha": alpha, "beta": beta, "resid_std": resid_std}


# ── Fast path: precomputed causal rolling-market-model AR series ──────────────
# event_car (above) fits a fresh OLS per event — exact but slow under permutation.
# precompute_ar builds a daily abnormal-return series ONCE using a trailing
# rolling market model (time-varying beta, shifted by `gap` so the estimation
# window never overlaps the day it scores). car_from_ar then reads any CAR as a
# cumulative-sum difference in O(1). test_event_model.py asserts the two agree.

def precompute_ar(basket_ret: pd.Series, mkt_ret: pd.Series,
                  est=EST_WIN, gap=EST_GAP):
    d = pd.concat([basket_ret.rename("b"), mkt_ret.rename("m")], axis=1).dropna()
    b, m = d["b"], d["m"]
    beta = b.rolling(est).cov(m) / m.rolling(est).var()
    alpha = b.rolling(est).mean() - beta * m.rolling(est).mean()
    beta_s, alpha_s = beta.shift(gap), alpha.shift(gap)   # exclude recent gap days
    ar = b - (alpha_s + beta_s * m)
    resid_std = ar.rolling(est).std().shift(gap)
    cum = ar.fillna(0.0).cumsum()
    return pd.DataFrame({"ar": ar, "cum": cum, "resid_std": resid_std,
                         "valid": ar.notna()}, index=d.index)


def car_from_ar(ar_df: pd.DataFrame, date, window=(0, 5)):
    idx = ar_df.index
    i0 = _pos_leq(idx, date)
    if i0 < 0:
        return None
    ev_lo, ev_hi = i0 + window[0], i0 + window[1]
    if ev_lo < 0 or ev_hi >= len(idx):
        return None
    if not bool(ar_df["valid"].iloc[ev_lo:ev_hi + 1].all()):
        return None
    cum = ar_df["cum"].values
    car = float(cum[ev_hi] - (cum[ev_lo - 1] if ev_lo > 0 else 0.0))
    L = ev_hi - ev_lo + 1
    rs = ar_df["resid_std"].iloc[i0]
    scar = car / (rs * np.sqrt(L)) if (np.isfinite(rs) and rs > 0) else np.nan
    return {"car": car, "scar": float(scar) if np.isfinite(scar) else np.nan, "L": L}


# ─────────────────────────────────────────────────────────────────────────────
# TEST STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def bmp_test(scars: np.ndarray):
    """Boehmer-Musumeci-Poulsen standardized cross-sectional test.
    Robust to event-induced variance. t = mean(SCAR)/(std(SCAR)/sqrt(N))."""
    scars = np.asarray(scars, float)
    scars = scars[np.isfinite(scars)]
    n = len(scars)
    if n < 3:
        return {"bmp_t": np.nan, "bmp_p": np.nan, "n": n}
    t = float(scars.mean() / (scars.std(ddof=1) / np.sqrt(n) + 1e-12))
    p = float(2 * (1 - stats.t.cdf(abs(t), df=n - 1)))
    return {"bmp_t": round(t, 3), "bmp_p": round(p, 4), "n": n}


def nonparam_test(cars: np.ndarray):
    """Sign test (binomial) + Wilcoxon signed-rank on directional CARs."""
    cars = np.asarray(cars, float)
    cars = cars[np.isfinite(cars)]
    n = len(cars)
    if n < 3:
        return {"pos_frac": np.nan, "sign_p": np.nan, "wilcoxon_p": np.nan, "n": n}
    n_pos = int((cars > 0).sum())
    sign_p = float(stats.binomtest(n_pos, n, 0.5).pvalue)
    try:
        wp = float(stats.wilcoxon(cars).pvalue)
    except Exception:
        wp = np.nan
    return {"pos_frac": round(n_pos / n, 3), "sign_p": round(sign_p, 4),
            "wilcoxon_p": round(wp, 4) if np.isfinite(wp) else None, "n": n}


def permutation_caar(ar_df, n_events, window, signs=None, n_perm=1000, seed=42):
    """Placebo test: draw n_events random valid dates, recompute mean directional
    CAR, build the null. The observed CAAR's empirical p vs this null is the key
    overfit/luck guard (are real event dates special, or would any dates do?)."""
    rng = np.random.default_rng(seed)
    idx = ar_df.index
    valid_lo = EST_WIN + EST_GAP + 5
    valid_hi = len(idx) - (abs(window[1]) + 5)
    if valid_hi <= valid_lo:
        return {"perm_p": np.nan, "n_perm": 0}
    # sign distribution preserved (shuffle signs across random dates)
    base_signs = np.asarray(signs, float) if signs is not None else np.ones(n_events)
    null = []
    for _ in range(n_perm):
        positions = rng.integers(valid_lo, valid_hi, size=n_events)
        s = rng.permutation(base_signs)
        cars = []
        for k, pos in enumerate(positions):
            r = car_from_ar(ar_df, idx[pos], window=window)
            if r is not None:
                cars.append(s[k] * r["car"])
        if cars:
            null.append(np.mean(cars))
    return {"null": np.asarray(null), "n_perm": len(null)}


# ─────────────────────────────────────────────────────────────────────────────
# CATALYST EVENT STUDY
# ─────────────────────────────────────────────────────────────────────────────

def catalyst_event_study(data, cat_df, window_name="short", direction="miner",
                         min_precision=("exact", "approx"), run_perm=True,
                         n_perm=1000):
    """Directional CAAR across catalysts for a given window.

    direction='miner' signs each CAR by miner_equity_dir (expected basket move);
    events with dir==0 are excluded from the directional family. The test asks:
    did exposed baskets move in the predicted direction around catalysts?"""
    window = WINDOWS[window_name]
    sign_col = "miner_equity_dir" if direction == "miner" else "metal_price_dir"
    sub = cat_df[cat_df["date_precision"].isin(min_precision)].copy()
    sub = sub[sub[sign_col] != 0]

    rows, scars, dcars, signs_used = [], [], [], []
    for _, e in sub.iterrows():
        basket_name = METAL_BASKET.get(e["metal"])
        if basket_name not in data["ar"]:
            continue
        r = car_from_ar(data["ar"][basket_name], e["event_date"], window=window)
        if r is None:
            continue
        sgn = float(e[sign_col])
        dcar = sgn * r["car"]      # directional CAR
        dscar = sgn * r["scar"]
        scars.append(dscar)
        dcars.append(dcar)
        signs_used.append(sgn)
        rows.append({"event_id": e["event_id"], "event_date": str(e["event_date"].date()),
                     "metal": e["metal"], "basket": basket_name,
                     "type": e["event_type"], "sign": sgn,
                     "car": round(r["car"], 4), "dir_car": round(dcar, 4),
                     "scar": round(r["scar"], 3) if np.isfinite(r["scar"]) else None,
                     "L": r["L"]})

    detail = pd.DataFrame(rows)
    out = {"window": window_name, "window_days": window, "direction": direction,
           "n_events": len(dcars), "detail": detail}
    if len(dcars) >= 3:
        out["caar"] = round(float(np.mean(dcars)), 4)
        out["caar_median"] = round(float(np.median(dcars)), 4)
        out.update(bmp_test(scars))
        out.update(nonparam_test(np.asarray(dcars)))
        if run_perm:
            # permutation matched per-event by basket is complex; use the most
            # common basket as a representative null (copper_pure if present).
            perm = _representative_perm(data, sub, window, signs_used, n_perm)
            if perm.get("n_perm", 0) > 0 and "caar" in out:
                null = perm["null"]
                out["perm_p"] = round(float(np.mean(np.abs(null) >= abs(out["caar"]))), 4)
                out["perm_null_mean"] = round(float(null.mean()), 4)
                out["n_perm"] = perm["n_perm"]
    return out


def _representative_perm(data, sub, window, signs_used, n_perm):
    """Pooled placebo: for each catalyst draw a random date in that catalyst's own
    basket and accumulate the directional CAR, so the null matches the real
    family's basket mix and event count."""
    rng = np.random.default_rng(123)
    events = []
    for _, e in sub.iterrows():
        bn = METAL_BASKET.get(e["metal"])
        if bn in data["ar"]:
            events.append((data["ar"][bn], float(e["miner_equity_dir"])))
    if not events:
        return {"n_perm": 0}
    null = []
    for _ in range(n_perm):
        cars = []
        for ar_df, sgn in events:
            idx = ar_df.index
            lo = EST_WIN + EST_GAP + 5
            hi = len(idx) - (abs(window[1]) + 5)
            if hi <= lo:
                continue
            pos = rng.integers(lo, hi)
            r = car_from_ar(ar_df, idx[pos], window=window)
            if r is not None:
                cars.append(sgn * r["car"])
        if cars:
            null.append(np.mean(cars))
    return {"null": np.asarray(null), "n_perm": len(null)}


# ─────────────────────────────────────────────────────────────────────────────
# PRICE-SHOCK EVENT STUDY (big-data base, trailing-quantile, no look-ahead)
# ─────────────────────────────────────────────────────────────────────────────

def detect_price_shocks(metal_ret: pd.Series, q=0.95, lookback=252, min_periods=120):
    """Trailing-quantile shock dates. A day is a +shock if the metal's daily
    return exceeds its trailing q-quantile (and -shock below 1-q). The quantile
    is computed on data through the PRIOR day (shift(1)) => knowable in real time."""
    r = metal_ret.dropna()
    hi = r.rolling(lookback, min_periods=min_periods).quantile(q).shift(1)
    lo = r.rolling(lookback, min_periods=min_periods).quantile(1 - q).shift(1)
    pos = r[(r > hi) & hi.notna()]
    neg = r[(r < lo) & lo.notna()]
    events = [(d, +1) for d in pos.index] + [(d, -1) for d in neg.index]
    events.sort()
    return events


def price_shock_study(data, metal, window_name="drift", q=0.95, n_perm=500):
    """Directional forward CAR after price shocks for one metal's exposed basket.
    Signs by shock direction => tests post-shock continuation (drift) vs reversal."""
    window = WINDOWS[window_name]
    basket_name = METAL_BASKET.get(metal)
    if basket_name not in data["ar"]:
        return None
    ar_df = data["ar"][basket_name]
    if metal not in data["metal_ret"].columns:
        return None
    events = detect_price_shocks(data["metal_ret"][metal], q=q)

    dcars, signs = [], []
    for d, sgn in events:
        r = car_from_ar(ar_df, d, window=window)
        if r is None:
            continue
        dcars.append(sgn * r["car"])
        signs.append(sgn)
    out = {"metal": metal, "basket": basket_name, "window": window_name,
           "n_shocks": len(dcars), "q": q}
    if len(dcars) >= 10:
        out["caar"] = round(float(np.mean(dcars)), 4)
        out.update(nonparam_test(np.asarray(dcars)))
        perm = permutation_caar(ar_df, len(dcars), window,
                                signs=signs, n_perm=n_perm)
        if perm.get("n_perm", 0) > 0:
            null = perm["null"]
            out["perm_p"] = round(float(np.mean(np.abs(null) >= abs(out["caar"]))), 4)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# MONTHLY EVENT FEATURES (no look-ahead) — the bridge into the predictor
# ─────────────────────────────────────────────────────────────────────────────

def catalyst_feature(cat_df, metal, monthly_index, halflife_days=HALFLIFE_DAYS,
                     sign_col="miner_equity_dir"):
    """Signed, exponentially-decayed catalyst intensity for `metal`, evaluated at
    each month-end t using only catalysts with date <= t (strictly causal)."""
    evs = cat_df[cat_df["metal"] == metal].copy()
    evs["d"] = pd.to_datetime(evs["event_date"])
    out = pd.Series(0.0, index=monthly_index, name=f"{metal}_cat")
    if evs.empty:
        return out
    dates = evs["d"].values.astype("datetime64[ns]")
    sgn = evs[sign_col].values.astype(float)
    lam = np.log(2) / halflife_days
    for t in monthly_index:
        dt = (np.datetime64(t) - dates) / np.timedelta64(1, "D")
        m = dt >= 0
        if m.any():
            out.loc[t] = float(np.sum(sgn[m] * np.exp(-lam * dt[m])))
    return out


def shock_feature(data, metal, monthly_index, halflife_days=HALFLIFE_DAYS,
                  q=0.95):
    """Signed, decayed price-shock intensity for `metal` at each month-end t,
    using only trailing-quantile shocks observed through t (causal)."""
    if metal not in data["metal_ret"].columns:
        return pd.Series(0.0, index=monthly_index, name=f"{metal}_shock")
    events = detect_price_shocks(data["metal_ret"][metal], q=q)
    if not events:
        return pd.Series(0.0, index=monthly_index, name=f"{metal}_shock")
    dates = np.array([np.datetime64(d) for d, _ in events])
    sgn = np.array([s for _, s in events], float)
    lam = np.log(2) / halflife_days
    out = pd.Series(0.0, index=monthly_index, name=f"{metal}_shock")
    for t in monthly_index:
        dt = (np.datetime64(t) - dates) / np.timedelta64(1, "D")
        m = dt >= 0
        if m.any():
            out.loc[t] = float(np.sum(sgn[m] * np.exp(-lam * dt[m])))
    return out


if __name__ == "__main__":
    # smoke test
    v3.sec("Event engine smoke test")
    data = load_daily()
    cats = load_catalysts()
    print(f"  catalysts: {len(cats)}  baskets: {len(data['baskets'])}  "
          f"spy days: {data['spy_ret'].dropna().shape[0]}")
    res = catalyst_event_study(data, cats, "short", run_perm=False)
    print(f"  catalyst CAAR[short] n={res['n_events']} caar={res.get('caar')} "
          f"bmp_t={res.get('bmp_t')} pos_frac={res.get('pos_frac')}")
