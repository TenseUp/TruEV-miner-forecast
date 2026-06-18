#!/usr/bin/env python3
"""
TruEV Event-Study Engine — v9

Five pre-registered alpha approaches (per BUILD_BRIEF):

  A. Metal-heterogeneous signed shock feature
     Pre-registered from v8: Pt/Cu/Li CONTINUE after upshocks, Pd REVERSES.
     Signed-drift multipliers: +1 for continuers, -1 for reversers.

  B. Event-type persistence weighting
     Different event types decay at different rates (pre-specified halflives):
       labor_strike: 21d, export_ban: 180d, demand_shock: 90d,
       price_shock: 30d, royalty_hike/mine_closure: 365d

  C. Cross-metal demand spillover
     EV-demand (lithium) should lead nickel and cobalt (battery supply chain).
     Pre-specified directed spillover matrix, not data-fitted.

  D. Event clustering signal
     Count supply-disruption events hitting a metal in trailing 63 days.
     Hypothesis: >=2 disruptions creates a supply-crunch regime that makes
     existing momentum signals MORE predictive (interaction term).

  E. Weekly rebalance overlay (sub-model)
     Weekly Sharpe OOS >= 2023-01 for top 2 sleeves (copper, lithium).
     Uses the 0-5 day event reaction window.

All params fixed BEFORE seeing OOS. OOS cutoff: 2024-07-01.
"""

import os
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _cand in (PARENT, os.path.join(PARENT, "scripts"), os.path.join(PARENT, "event_model_v8")):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import truev_model_v3 as v3

CATALYST_CSV_V9 = os.path.join(HERE, "catalyst_events_v9.csv")
OUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# PRE-REGISTERED PARAMETERS (fixed before OOS, per v9 mandate)
# ══════════════════════════════════════════════════════════════════════════════

# Approach A: metal-heterogeneous signed shock multipliers (from v8 in-sample)
# Pt/Cu/Li continue after upshocks (+1), Pd reverses (-1), Ni/Co weak (0)
POST_SHOCK_DRIFT_SIGNS = {
    "copper": +1,
    "lithium": +1,
    "platinum": +1,
    "palladium": -1,
    "nickel": 0,
    "cobalt": 0,
}

# Approach B: event-type-specific halflives (pre-specified, days)
EVENT_TYPE_HALFLIVES = {
    "labor_strike": 21,
    "labor_protest": 21,
    "export_ban": 180,
    "export_relax": 90,
    "demand_shock": 90,
    "demand_policy": 90,
    "demand_collapse": 90,
    "price_shock": 30,
    "price_print": 30,
    "price_peak": 30,
    "price_regime": 60,
    "royalty_hike": 365,
    "mine_closure": 365,
    "mine_suspension": 180,
    "mine_accident": 180,
    "mine_restart": 90,
    "market_halt": 30,
    "nationalization": 365,
    "capex_cut": 180,
    "sanctions": 365,
    "sanctions_risk": 180,
    "power_crisis": 90,
    "ESG_halt": 180,
    "discovery": 90,
}
DEFAULT_HALFLIFE = 63

# Approach C: cross-metal spillover matrix (pre-specified from supply-chain logic)
# Battery metals: lithium event -> also affects nickel, cobalt
# PGM auto-catalysts: platinum event -> also affects palladium and vice versa
# Format: source_metal -> [(target_metal, weight)]
SPILLOVER_MATRIX = {
    "lithium": [("nickel", 0.5), ("cobalt", 0.3)],
    "nickel": [("cobalt", 0.3), ("lithium", 0.2)],
    "cobalt": [("nickel", 0.3), ("lithium", 0.2)],
    "platinum": [("palladium", 0.6)],
    "palladium": [("platinum", 0.6)],
    "copper": [],
}

# Approach D: event clustering window
CLUSTER_WINDOW_DAYS = 63
CLUSTER_THRESHOLD = 2

# metal -> exposed basket used for event reactions
METAL_BASKET = {
    "copper": "copper_pure",
    "lithium": "lithium",
    "nickel": "nickel",
    "cobalt": "cobalt",
    "platinum": "pgm",
    "palladium": "pgm",
}

# Event-study windows
WINDOWS = {"pre": (-1, 1), "short": (0, 5), "drift": (0, 20)}
EST_WIN = 250
EST_GAP = 10
MIN_EST = 120


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_daily():
    """Daily returns: per-metal, per-basket, and SPY market factor."""
    metals = v3.load_all_metals()
    miners = v3.load_all_miners()
    spy = v3.load_etf("SPY")

    metal_ret = metals.pct_change()
    miner_ret = miners.pct_change()
    spy_ret = spy.pct_change().rename("SPY")

    baskets = {}
    for name, members in v3.BASKET_MEMBERS.items():
        live = [m for m in members if m in miner_ret.columns]
        if live:
            baskets[name] = miner_ret[live].mean(axis=1).rename(name)

    ar_cache = {}
    for bn in set(METAL_BASKET.values()):
        if bn in baskets:
            ar_cache[bn] = precompute_ar(baskets[bn], spy_ret)

    return {"metal_ret": metal_ret, "miner_ret": miner_ret,
            "spy_ret": spy_ret, "baskets": baskets, "ar": ar_cache,
            "metals": metals, "miners": miners}


def load_catalysts_v9():
    if not os.path.exists(CATALYST_CSV_V9):
        raise FileNotFoundError(f"Run build_catalyst_db_v9.py first: {CATALYST_CSV_V9}")
    df = pd.read_csv(CATALYST_CSV_V9, parse_dates=["event_date"])
    return df.sort_values("event_date").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# ABNORMAL RETURNS (from v8, no lookahead)
# ══════════════════════════════════════════════════════════════════════════════

def _pos_leq(index, date):
    return int(index.searchsorted(pd.Timestamp(date), side="right") - 1)


def precompute_ar(basket_ret, mkt_ret, est=EST_WIN, gap=EST_GAP):
    d = pd.concat([basket_ret.rename("b"), mkt_ret.rename("m")], axis=1).dropna()
    b, m = d["b"], d["m"]
    beta = b.rolling(est).cov(m) / m.rolling(est).var()
    alpha = b.rolling(est).mean() - beta * m.rolling(est).mean()
    beta_s, alpha_s = beta.shift(gap), alpha.shift(gap)
    ar = b - (alpha_s + beta_s * m)
    resid_std = ar.rolling(est).std().shift(gap)
    cum = ar.fillna(0.0).cumsum()
    return pd.DataFrame({"ar": ar, "cum": cum, "resid_std": resid_std,
                         "valid": ar.notna()}, index=d.index)


def car_from_ar(ar_df, date, window=(0, 5)):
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


# ══════════════════════════════════════════════════════════════════════════════
# PRICE SHOCK DETECTION (from v8)
# ══════════════════════════════════════════════════════════════════════════════

def detect_price_shocks(metal_ret, q=0.95, lookback=252, min_periods=120):
    r = metal_ret.dropna()
    hi = r.rolling(lookback, min_periods=min_periods).quantile(q).shift(1)
    lo = r.rolling(lookback, min_periods=min_periods).quantile(1 - q).shift(1)
    pos = r[(r > hi) & hi.notna()]
    neg = r[(r < lo) & lo.notna()]
    events = [(d, +1) for d in pos.index] + [(d, -1) for d in neg.index]
    events.sort()
    return events


# ══════════════════════════════════════════════════════════════════════════════
# TEST STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

def bmp_test(scars):
    scars = np.asarray(scars, float)
    scars = scars[np.isfinite(scars)]
    n = len(scars)
    if n < 3:
        return {"bmp_t": np.nan, "bmp_p": np.nan, "n": n}
    t = float(scars.mean() / (scars.std(ddof=1) / np.sqrt(n) + 1e-12))
    p = float(2 * (1 - stats.t.cdf(abs(t), df=n - 1)))
    return {"bmp_t": round(t, 3), "bmp_p": round(p, 4), "n": n}


def nonparam_test(cars):
    cars = np.asarray(cars, float)
    cars = cars[np.isfinite(cars)]
    n = len(cars)
    if n < 3:
        return {"pos_frac": np.nan, "sign_p": np.nan, "n": n}
    n_pos = int((cars > 0).sum())
    sign_p = float(stats.binomtest(n_pos, n, 0.5).pvalue)
    return {"pos_frac": round(n_pos / n, 3), "sign_p": round(sign_p, 4), "n": n}


def permutation_caar(ar_df, n_events, window, signs=None, n_perm=1000, seed=42):
    rng = np.random.default_rng(seed)
    idx = ar_df.index
    valid_lo = EST_WIN + EST_GAP + 5
    valid_hi = len(idx) - (abs(window[1]) + 5)
    if valid_hi <= valid_lo:
        return {"perm_p": np.nan, "n_perm": 0}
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


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH A: METAL-HETEROGENEOUS SIGNED SHOCK FEATURE
# ══════════════════════════════════════════════════════════════════════════════

def shock_feature_signed(data, metal, monthly_index, halflife_days=30, q=0.95):
    """Signed post-shock drift feature using pre-registered metal-specific signs.

    For metals that CONTINUE after upshocks (Cu/Li/Pt): +1 * shock_sign
    For metals that REVERSE after upshocks (Pd): -1 * shock_sign
    """
    drift_sign = POST_SHOCK_DRIFT_SIGNS.get(metal, 0)
    if drift_sign == 0 or metal not in data["metal_ret"].columns:
        return pd.Series(0.0, index=monthly_index, name=f"{metal}_drift")

    events = detect_price_shocks(data["metal_ret"][metal], q=q)
    if not events:
        return pd.Series(0.0, index=monthly_index, name=f"{metal}_drift")

    dates = np.array([np.datetime64(d) for d, _ in events])
    sgn = np.array([s * drift_sign for _, s in events], float)
    lam = np.log(2) / halflife_days
    out = pd.Series(0.0, index=monthly_index, name=f"{metal}_drift")
    for t in monthly_index:
        dt = (np.datetime64(t) - dates) / np.timedelta64(1, "D")
        m = dt >= 0
        if m.any():
            out.loc[t] = float(np.sum(sgn[m] * np.exp(-lam * dt[m])))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH B: EVENT-TYPE PERSISTENCE WEIGHTING
# ══════════════════════════════════════════════════════════════════════════════

def catalyst_feature_typed(cat_df, metal, monthly_index, sign_col="miner_equity_dir"):
    """Catalyst feature with event-type-specific halflives."""
    evs = cat_df[cat_df["metal"] == metal].copy()
    evs["d"] = pd.to_datetime(evs["event_date"])
    out = pd.Series(0.0, index=monthly_index, name=f"{metal}_cat_typed")
    if evs.empty:
        return out

    dates = evs["d"].values.astype("datetime64[ns]")
    sgn = evs[sign_col].values.astype(float)
    halflives = np.array([EVENT_TYPE_HALFLIVES.get(et, DEFAULT_HALFLIFE)
                          for et in evs["event_type"]])
    lambdas = np.log(2) / halflives

    for t in monthly_index:
        dt = (np.datetime64(t) - dates) / np.timedelta64(1, "D")
        m = dt >= 0
        if m.any():
            out.loc[t] = float(np.sum(sgn[m] * np.exp(-lambdas[m] * dt[m])))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH C: CROSS-METAL DEMAND SPILLOVER
# ══════════════════════════════════════════════════════════════════════════════

def catalyst_feature_spillover(cat_df, metal, monthly_index, sign_col="miner_equity_dir"):
    """Catalyst feature including spillover from related metals."""
    # Direct effect
    direct = catalyst_feature_typed(cat_df, metal, monthly_index, sign_col)

    # Spillover from other metals
    spillover = pd.Series(0.0, index=monthly_index, name=f"{metal}_spillover")
    for source_metal, targets in SPILLOVER_MATRIX.items():
        for target_metal, weight in targets:
            if target_metal == metal:
                src_feat = catalyst_feature_typed(cat_df, source_metal, monthly_index, sign_col)
                spillover = spillover + weight * src_feat

    combined = (direct + spillover).rename(f"{metal}_cat_spill")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH D: EVENT CLUSTERING SIGNAL
# ══════════════════════════════════════════════════════════════════════════════

SUPPLY_DISRUPTION_TYPES = {
    "labor_strike", "labor_protest", "export_ban", "mine_closure",
    "mine_suspension", "mine_accident", "sanctions", "sanctions_risk",
    "power_crisis", "ESG_halt", "market_halt"
}


def event_cluster_count(cat_df, metal, monthly_index, window_days=CLUSTER_WINDOW_DAYS):
    """Count supply-disruption events in trailing window."""
    evs = cat_df[(cat_df["metal"] == metal) &
                 (cat_df["event_type"].isin(SUPPLY_DISRUPTION_TYPES))].copy()
    evs["d"] = pd.to_datetime(evs["event_date"])
    out = pd.Series(0, index=monthly_index, name=f"{metal}_cluster")
    if evs.empty:
        return out

    dates = evs["d"].values.astype("datetime64[ns]")
    for t in monthly_index:
        dt = (np.datetime64(t) - dates) / np.timedelta64(1, "D")
        out.loc[t] = int(((dt >= 0) & (dt <= window_days)).sum())
    return out


def supply_crunch_regime(cat_df, metal, monthly_index, threshold=CLUSTER_THRESHOLD):
    """Binary indicator: supply crunch regime when >= threshold disruptions in window."""
    count = event_cluster_count(cat_df, metal, monthly_index)
    return (count >= threshold).astype(int).rename(f"{metal}_crunch")


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH E: WEEKLY REBALANCE OVERLAY
# ══════════════════════════════════════════════════════════════════════════════

def build_weekly_features(data, metal, weekly_index):
    """Build weekly event features for the 0-5 day reaction window."""
    if metal not in data["metal_ret"].columns:
        return pd.Series(0.0, index=weekly_index, name=f"{metal}_w")

    # Weekly metal returns (past week)
    metal_w = data["metal_ret"][metal].resample("W-FRI").sum()
    metal_w = metal_w.reindex(weekly_index, method="ffill")

    return metal_w.rename(f"{metal}_ret_w")


def weekly_basket_ret(data, basket_name, weekly_index):
    """Weekly basket returns."""
    if basket_name not in data["baskets"]:
        return pd.Series(dtype=float)
    return data["baskets"][basket_name].resample("W-FRI").sum().reindex(weekly_index)


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED V9 FEATURE SET
# ══════════════════════════════════════════════════════════════════════════════

def build_v9_features(data, cat_df, monthly_index):
    """Build all v9 feature types for monthly model."""
    feats = {}

    for metal in METAL_BASKET:
        # Approach A: signed shock drift
        feats[f"{metal}_drift"] = shock_feature_signed(data, metal, monthly_index)

        # Approach B: typed catalyst (replaces single-halflife v8)
        feats[f"{metal}_cat_typed"] = catalyst_feature_typed(cat_df, metal, monthly_index)

        # Approach C: spillover catalyst
        feats[f"{metal}_cat_spill"] = catalyst_feature_spillover(cat_df, metal, monthly_index)

        # Approach D: cluster count and crunch regime
        feats[f"{metal}_cluster"] = event_cluster_count(cat_df, metal, monthly_index)
        feats[f"{metal}_crunch"] = supply_crunch_regime(cat_df, metal, monthly_index)

    return pd.DataFrame(feats)


# ══════════════════════════════════════════════════════════════════════════════
# EVENT STUDY FUNCTIONS (from v8)
# ══════════════════════════════════════════════════════════════════════════════

def catalyst_event_study(data, cat_df, window_name="short", direction="miner",
                         min_precision=("exact", "approx"), run_perm=True, n_perm=1000):
    """Directional CAAR across catalysts."""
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
        dcar = sgn * r["car"]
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
            perm = _representative_perm(data, sub, window, signs_used, n_perm)
            if perm.get("n_perm", 0) > 0 and "caar" in out:
                null = perm["null"]
                out["perm_p"] = round(float(np.mean(np.abs(null) >= abs(out["caar"]))), 4)
    return out


def _representative_perm(data, sub, window, signs_used, n_perm):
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


def price_shock_study(data, metal, window_name="drift", q=0.95, n_perm=500):
    """Directional forward CAR after price shocks."""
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
        perm = permutation_caar(ar_df, len(dcars), window, signs=signs, n_perm=n_perm)
        if perm.get("n_perm", 0) > 0:
            null = perm["null"]
            out["perm_p"] = round(float(np.mean(np.abs(null) >= abs(out["caar"]))), 4)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MAIN (smoke test)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    v3.sec("Event engine v9 smoke test")
    data = load_daily()
    cats = load_catalysts_v9()
    print(f"  catalysts: {len(cats)}  baskets: {len(data['baskets'])}  "
          f"spy days: {data['spy_ret'].dropna().shape[0]}")

    # Test catalyst study
    res = catalyst_event_study(data, cats, "short", run_perm=False)
    print(f"  catalyst CAAR[short] n={res['n_events']} caar={res.get('caar')} "
          f"bmp_t={res.get('bmp_t')} pos_frac={res.get('pos_frac')}")

    # Test v9 features
    metals = v3.load_all_metals()
    feat_base = v3.compute_features(metals)
    midx = feat_base.index
    v9_feats = build_v9_features(data, cats, midx)
    print(f"\n  v9 features: {v9_feats.shape[1]} columns")
    print(f"  sample copper_drift range: [{v9_feats['copper_drift'].min():.3f}, {v9_feats['copper_drift'].max():.3f}]")
    print(f"  sample copper_crunch sum: {v9_feats['copper_crunch'].sum()}")

    # Pre-registered drift signs summary
    print(f"\n  Pre-registered drift signs:")
    for m, s in POST_SHOCK_DRIFT_SIGNS.items():
        label = "continue" if s == +1 else ("reverse" if s == -1 else "neutral")
        print(f"    {m:<10}: {s:+d} ({label})")
