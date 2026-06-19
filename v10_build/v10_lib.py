#!/usr/bin/env python3
"""
TruEV v10 — core library.

Design goal: raise the deployable book's *forward* Sharpe honestly, by adding
genuinely orthogonal, literature-robust return streams (cross-sectional equity
momentum, time-series trend) and volatility management, then diversifying —
NOT by re-tuning the 4 metal-driven baseline sleeves on the holdout.

Every signal here is no-lookahead by construction:
  - features at month t use only prices <= t
  - positions taken at close of month t earn month t+1 return (target = .shift(-1))
  - walk-forward / trailing estimates never see future data
  - 20bps one-way costs on turnover
  - OOS (>= 2024-07-01) is reported, NEVER used to choose params or admit sleeves
"""
import os
import sys
import numpy as np
import pandas as pd

_PARENT = "/home/tense/truflation"
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import warnings
warnings.filterwarnings("ignore")

import truev_model_v3 as v3
import truev_model_v5 as v5

OUT_DIR        = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT_DIR, exist_ok=True)

OOS_START      = pd.Timestamp("2024-07-01")   # true holdout
TC             = v3.TC                          # 20 bps one-way
TARGET_VOL_ANN = v5.TARGET_VOL_ANN             # 0.15
TARGET_VOL_M   = TARGET_VOL_ANN / np.sqrt(12)
MAX_LEV        = v5.MAX_LEV                     # 2.0
VOL_LOOKBACK   = v5.VOL_LOOKBACK               # 12 months

# Baseline sleeves carried over UNCHANGED from v8/v9 (the deployable book).
SLEEVES = [
    ("copper_vol_3m", "copper_pure", 3, "copper", "Cu vol_3m -> Cu pure"),
    ("lithium_ret_1m", "battery",    1, "lithium", "Li ret_1m -> Battery"),
    ("platinum_ret_3m", "pgm",       1, "platinum", "Pt ret_3m -> PGM"),
    ("nickel_ret_3m",  "nickel",     1, "nickel", "Ni ret_3m -> Ni"),
]


# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_all():
    """Daily metals + miners, monthly miner returns, monthly miner prices, feats."""
    metals = v3.load_all_metals()
    miners = v3.load_all_miners()
    feat   = v3.compute_features(metals)            # monthly, .resample('M').last
    miner_m = v3.monthly_ret(miners)                # monthly returns
    miner_p = miners.resample("M").last()           # monthly prices (for momentum)
    baskets = v3.build_baskets(miner_m)
    return {"metals": metals, "miners": miners, "feat": feat,
            "miner_m": miner_m, "miner_p": miner_p, "baskets": baskets}


def perf(r, label="x"):
    return v5.perf(r.dropna(), label)


def sharpe(r):
    r = r.dropna()
    if len(r) < 6 or r.std() == 0:
        return np.nan
    return float(r.mean() / r.std() * np.sqrt(12))


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE SLEEVE ENGINE (identical logic to v9 walk_forward_multi)
# ─────────────────────────────────────────────────────────────────────────────
def wf_ols_sleeve(feats, basket_raw, fwd, min_train=36, tc=TC):
    """Expanding-window OLS sign forecast, vol-targeted, costed. One sleeve."""
    import statsmodels.api as sm
    cols = list(feats.columns)
    df = pd.concat([feats,
                    basket_raw.rename("raw"),
                    basket_raw.shift(-fwd).rename("r")], axis=1).dropna()
    if len(df) < min_train + 6:
        return pd.Series(dtype=float)
    trail_vol = df["raw"].rolling(VOL_LOOKBACK).std()
    recs, prev = [], 0.0
    for i in range(min_train, len(df)):
        train = df.iloc[:i]
        try:
            X = sm.add_constant(train[cols].values, has_constant="add")
            m = sm.OLS(train["r"].values, X).fit()
            xrow = np.concatenate([[1.0], df[cols].iloc[i].values])
            pred = float(m.predict(xrow.reshape(1, -1))[0])
        except Exception:
            pred = np.nan
        base = float(np.sign(pred)) if not np.isnan(pred) else 0.0
        vol = trail_vol.iloc[i]
        lev = 0.0 if (np.isnan(vol) or vol <= 0) else float(
            np.clip(TARGET_VOL_M / vol, 0, MAX_LEV))
        pos = base * lev
        cost = tc * abs(pos - prev)
        prev = pos
        recs.append({"date": df.index[i], "ls_ret": df["r"].iloc[i] * pos - cost})
    return pd.DataFrame(recs).set_index("date")["ls_ret"]


def baseline_sleeves(data):
    """Return dict label -> monthly return series for the 4 baseline sleeves."""
    feat, baskets = data["feat"], data["baskets"]
    out = {}
    for base_f, bk, fwd, metal, label in SLEEVES:
        if base_f in feat.columns and bk in baskets:
            s = wf_ols_sleeve(feat[[base_f]], baskets[bk], fwd)
            if len(s) >= 10:
                out[label] = s
    return out


# ─────────────────────────────────────────────────────────────────────────────
# NEW ALPHA SLEEVE 1 — CROSS-SECTIONAL MINER MOMENTUM (12-1, dollar-neutral)
# ─────────────────────────────────────────────────────────────────────────────
def xs_momentum(miner_p, miner_m, lookback=12, skip=1, frac=1/3,
                min_names=6, tc=TC, vol_manage=True):
    """Long top / short bottom tercile by 12-1m momentum. Pre-registered params."""
    # momentum at month t = price_{t-skip} / price_{t-skip-lookback} - 1  (<= t)
    mom = miner_p.shift(skip) / miner_p.shift(skip + lookback) - 1.0
    fwd = miner_m.shift(-1)                    # month t+1 realized return
    idx = mom.index
    recs, prev_w = [], None
    for t in idx:
        m_t = mom.loc[t].dropna()
        r_next = fwd.loc[t] if t in fwd.index else pd.Series(dtype=float)
        valid = m_t.index.intersection(r_next.dropna().index)
        if len(valid) < min_names:
            continue
        m_t = m_t[valid].sort_values()
        k = max(1, int(np.floor(len(valid) * frac)))
        shorts, longs = m_t.index[:k], m_t.index[-k:]
        w = pd.Series(0.0, index=valid)
        w[longs]  = +1.0 / len(longs)
        w[shorts] = -1.0 / len(shorts)
        ret = float((w * r_next[valid]).sum())
        # turnover cost
        if prev_w is None:
            turn = w.abs().sum()
        else:
            allnames = w.index.union(prev_w.index)
            turn = (w.reindex(allnames, fill_value=0)
                    - prev_w.reindex(allnames, fill_value=0)).abs().sum()
        prev_w = w
        recs.append({"date": t, "gross_ret": ret - tc * turn})
    if not recs:
        return pd.Series(dtype=float)
    s = pd.DataFrame(recs).set_index("date")["gross_ret"]
    return volatility_manage(s) if vol_manage else s


# ─────────────────────────────────────────────────────────────────────────────
# GENERIC CROSS-SECTIONAL LONG-SHORT (for reversal, low-vol; momentum reuses it)
# ─────────────────────────────────────────────────────────────────────────────
def xs_longshort(score, miner_m, frac=1/3, min_names=6, tc=TC,
                 vol_manage=True, long_high=True):
    """Dollar-neutral tercile long-short on a cross-sectional score known at t.

    score: DataFrame (date x name), value at t uses only data <= t.
    long_high=True -> long the high-score tercile, short the low.
    Position taken at close of t, earns month t+1 return.
    """
    fwd = miner_m.shift(-1)
    recs, prev_w = [], None
    for t in score.index:
        s_t = score.loc[t].dropna()
        r_next = fwd.loc[t] if t in fwd.index else pd.Series(dtype=float)
        valid = s_t.index.intersection(r_next.dropna().index)
        if len(valid) < min_names:
            continue
        s_t = s_t[valid].sort_values()
        k = max(1, int(np.floor(len(valid) * frac)))
        lo, hi = s_t.index[:k], s_t.index[-k:]
        longs, shorts = (hi, lo) if long_high else (lo, hi)
        w = pd.Series(0.0, index=valid)
        w[longs]  = +1.0 / len(longs)
        w[shorts] = -1.0 / len(shorts)
        ret = float((w * r_next[valid]).sum())
        if prev_w is None:
            turn = w.abs().sum()
        else:
            alln = w.index.union(prev_w.index)
            turn = (w.reindex(alln, fill_value=0)
                    - prev_w.reindex(alln, fill_value=0)).abs().sum()
        prev_w = w
        recs.append({"date": t, "gross_ret": ret - tc * turn})
    if not recs:
        return pd.Series(dtype=float)
    s = pd.DataFrame(recs).set_index("date")["gross_ret"]
    return volatility_manage(s) if vol_manage else s


def xs_reversal(miner_p, miner_m, vol_manage=True, **kw):
    """1-month cross-sectional reversal: long last month's losers."""
    score = -miner_m                       # -ret_t (known at close t)
    return xs_longshort(score, miner_m, long_high=True, vol_manage=vol_manage, **kw)


def xs_lowvol(miner_p, miner_m, vol_lb=12, vol_manage=True, **kw):
    """Low-volatility anomaly: long low trailing-vol names, short high-vol."""
    logret = np.log(miner_p / miner_p.shift(1))
    vol = logret.rolling(vol_lb).std()     # trailing, <= t
    return xs_longshort(-vol, miner_m, long_high=True, vol_manage=vol_manage, **kw)


def perm_pvalue_xs_score(score, miner_m, n=400, seed=11, **kw):
    """Null: keep the score ranking, shuffle which name's FUTURE return it earns."""
    actual = sharpe(xs_longshort(score, miner_m, vol_manage=False, **kw))
    if not np.isfinite(actual):
        return np.nan
    rng = np.random.default_rng(seed)
    cols = list(miner_m.columns)
    cnt = 0
    for _ in range(n):
        perm = list(rng.permutation(cols))
        mm = miner_m.copy(); mm.columns = perm; mm = mm[cols]
        s = sharpe(xs_longshort(score, mm, vol_manage=False, **kw))
        if np.isfinite(s) and s >= actual:
            cnt += 1
    return (cnt + 1) / (n + 1)


# ─────────────────────────────────────────────────────────────────────────────
# TIME-SERIES METAL TREND traded via matched basket (macro trend)
# ─────────────────────────────────────────────────────────────────────────────
def ts_trend_metals(data, lookback=12, tc=TC, vol_manage=True):
    """Per metal: position in its basket = sign(metal trailing trend), inverse-vol
    sized, averaged across metals. Distinct from the baseline OLS feature map."""
    metals, baskets = data["metals"], data["baskets"]
    pairs = {"copper": "copper_pure", "lithium": "battery", "platinum": "pgm",
             "nickel": "nickel", "palladium": "pgm", "cobalt": "cobalt"}
    streams = {}
    for metal, bk in pairs.items():
        if metal not in metals.columns or bk not in baskets:
            continue
        mp = metals[metal].resample("M").last()
        sig = np.sign(mp / mp.shift(lookback) - 1.0)
        tgt = baskets[bk]
        df = pd.concat([sig.rename("s"), tgt.rename("raw"),
                        tgt.shift(-1).rename("r")], axis=1).dropna()
        if len(df) < 40:
            continue
        tv = df["raw"].rolling(VOL_LOOKBACK).std()
        lev = (TARGET_VOL_M / tv).clip(0, MAX_LEV)
        pos = df["s"] * lev
        cost = tc * pos.diff().abs().fillna(pos.abs())
        streams[metal] = (pos * df["r"] - cost)
    if not streams:
        return pd.Series(dtype=float)
    s = pd.concat(streams, axis=1).mean(axis=1).dropna()
    return volatility_manage(s) if vol_manage else s


# ─────────────────────────────────────────────────────────────────────────────
# MANAGED-FUTURES TREND OVERLAY — TSMOM on commodity futures (CTA diversifier)
# ─────────────────────────────────────────────────────────────────────────────
def ts_trend_futures(lookbacks=(12,), tc=TC, vol_manage=True, exclude=None,
                     min_months=60):
    """Time-series momentum on the commodity futures in the data package.

    Per contract: position = mean(sign(trailing-L return)) over `lookbacks`,
    inverse-vol sized, capped; earns next-month return; averaged across live
    contracts. Classic managed-futures (Moskowitz-Ooi-Pedersen). No-lookahead:
    signal at t uses prices <= t, realized return is t+1.
    """
    fpath = os.path.join(v3.DATA_DIR, "fmp_futures_proxy_daily_prices.csv")
    fut = pd.read_csv(fpath, parse_dates=["date"])
    exclude = set(exclude or [])
    cols = {}
    for sym, d in fut.groupby("symbol"):
        if sym in exclude:
            continue
        px = d.set_index("date")["price"].resample("M").last().dropna()
        if len(px) >= min_months:
            cols[sym] = px
    if not cols:
        return pd.Series(dtype=float)
    panel = pd.DataFrame(cols).sort_index()
    return tsmom_panel(panel, lookbacks=lookbacks, tc=tc, vol_manage=vol_manage)


def tsmom_panel(px, lookbacks=(12,), tc=TC, vol_manage=True):
    """Diversified time-series-momentum on a monthly price panel (date x asset).

    Per asset: position = mean(sign(trailing-L return)) inverse-vol sized;
    earns next-month return; averaged across live assets. No-lookahead: the
    signal at t uses prices <= t, realized return is t+1."""
    streams = {}
    for sym in px.columns:
        s = px[sym].dropna()
        if len(s) < 24:
            continue
        sig = sum(np.sign(s / s.shift(L) - 1.0) for L in lookbacks) / len(lookbacks)
        ann_vol = (np.log(s / s.shift(1))).rolling(VOL_LOOKBACK).std() * np.sqrt(12)
        lev = (TARGET_VOL_ANN / ann_vol).clip(0, MAX_LEV)
        pos = sig * lev                              # known at t
        fwd = s.pct_change().shift(-1)              # month t+1 return
        cost = tc * pos.diff().abs().fillna(pos.abs())
        streams[sym] = (pos * fwd - cost).dropna()
    if not streams:
        return pd.Series(dtype=float)
    out = pd.concat(streams, axis=1).mean(axis=1).dropna()
    return volatility_manage(out) if vol_manage else out


# ─────────────────────────────────────────────────────────────────────────────
# NEW ALPHA SLEEVE 2 — TIME-SERIES TREND, MINER PANEL (diversified)
# ─────────────────────────────────────────────────────────────────────────────
def ts_trend_miners(miner_p, miner_m, lookbacks=(12,), tc=TC, vol_manage=True):
    """Per-name trend, inverse-vol sized, averaged across live names.

    Signal = mean over `lookbacks` of sign(trailing-L return). A single 12m
    lookback reproduces classic TSMOM; the (3,6,12) ensemble is the standard
    managed-futures spec (pre-registered, not tuned)."""
    sig = sum(np.sign(miner_p / miner_p.shift(L) - 1.0)
              for L in lookbacks) / len(lookbacks)               # signal <= t, in [-1,1]
    logret = np.log(miner_p / miner_p.shift(1))
    nvol = logret.rolling(VOL_LOOKBACK).std() * np.sqrt(12)       # ann vol, trailing
    lev = (TARGET_VOL_ANN / nvol).clip(0, MAX_LEV)
    pos = (sig * lev)                                             # known at t
    fwd = miner_m.shift(-1)
    contrib = pos * fwd                                           # per-name pnl in t+1
    dpos = pos.fillna(0).diff().abs()
    cost = tc * dpos
    net = (contrib - cost)
    s = net.mean(axis=1).dropna()                                # equal-weight names
    return volatility_manage(s) if vol_manage else s


# ─────────────────────────────────────────────────────────────────────────────
# NEW ALPHA SLEEVE 3 (data-limited) — FUTURES-BASIS CARRY PROXY (Cu/Pt/Pd)
# ─────────────────────────────────────────────────────────────────────────────
def carry_proxy(data, tc=TC, vol_manage=True):
    """Trade each metal's basket in the sign of (front-future / spot - 1).

    Honest caveat: only front-month futures exist (no real term structure), so
    this is a weak basis proxy, not true carry. Reported, not relied upon.
    """
    import statsmodels.api as sm  # noqa
    fpath = os.path.join(v3.DATA_DIR, "fmp_futures_proxy_daily_prices.csv")
    fut = pd.read_csv(fpath, parse_dates=["date"])
    pair = {"copper": ("HGUSD", "copper_pure"),
            "platinum": ("PLUSD", "pgm"),
            "palladium": ("PAUSD", "pgm")}
    metals = data["metals"]; baskets = data["baskets"]
    sleeves = {}
    for metal, (sym, bk) in pair.items():
        if bk not in baskets or metal not in metals.columns:
            continue
        fser = (fut[fut["symbol"] == sym].set_index("date")["price"]
                .resample("M").last())
        spot = metals[metal].resample("M").last()
        basis = (fser / spot - 1.0).reindex(spot.index)
        sig = np.sign(basis)                      # contango(+)/backwardation(-)
        tgt = baskets[bk].shift(-1)
        df = pd.concat([sig.rename("s"), tgt.rename("r")], axis=1).dropna()
        if len(df) < 24:
            continue
        pos = df["s"]
        cost = tc * pos.diff().abs().fillna(pos.abs())
        s = (pos * df["r"] - cost)
        sleeves[f"carry_{metal}"] = volatility_manage(s) if vol_manage else s
    return sleeves


# ─────────────────────────────────────────────────────────────────────────────
# VOLATILITY MANAGEMENT (Barroso–Santa-Clara): scale by trailing realized vol
# ─────────────────────────────────────────────────────────────────────────────
def volatility_manage(r, target=TARGET_VOL_ANN, lookback=VOL_LOOKBACK, cap=MAX_LEV):
    """Scale exposure by target/trailing_vol, using ONLY past vol (shift(1))."""
    r = r.dropna()
    if len(r) < lookback + 2:
        return r
    tvol = (r.rolling(lookback).std() * np.sqrt(12)).shift(1)   # lag => no lookahead
    lev = (target / tvol).clip(0, cap)
    return (r * lev).dropna()


# ─────────────────────────────────────────────────────────────────────────────
# COMBINATION
# ─────────────────────────────────────────────────────────────────────────────
def combine(sleeves, scheme="eqrisk", target=TARGET_VOL_ANN):
    """Combine sleeve return series. scheme: 'equal' | 'eqrisk' (trailing invvol)."""
    mat = pd.concat(sleeves, axis=1)
    if scheme == "equal":
        book = mat.mean(axis=1)
    else:  # equal-risk via TRAILING inverse vol (no lookahead)
        tvol = mat.rolling(VOL_LOOKBACK).std().shift(1)
        w = (1.0 / tvol)
        w = w.div(w.sum(axis=1), axis=0)
        book = (mat * w).sum(axis=1)
    return book.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# RIGOR — shrinkage forward Sharpe, permutation tests
# ─────────────────────────────────────────────────────────────────────────────
def shrinkage_sharpe(book):
    """Empirical-Bayes blend of full-sample and OOS Sharpe (same as v9 audit)."""
    full = book.dropna()
    oos = full[full.index >= OOS_START]
    if len(oos) < 4:
        return {"full_sharpe": sharpe(full), "oos_sharpe": np.nan,
                "shrinkage_forward_sharpe": sharpe(full)}
    sh_f, n_f = sharpe(full), len(full)
    sh_o, n_o = sharpe(oos), len(oos)
    se_f = np.sqrt((1 + 0.5 * sh_f**2) / n_f)
    se_o = np.sqrt((1 + 0.5 * sh_o**2) / n_o)
    wf, wo = 1 / se_f**2, 1 / se_o**2
    shrunk = (wf * sh_f + wo * sh_o) / (wf + wo)
    return {"full_sharpe": round(sh_f, 3), "se_full": round(se_f, 3),
            "oos_sharpe": round(sh_o, 3), "se_oos": round(se_o, 3),
            "oos_n": n_o, "shrinkage_forward_sharpe": round(shrunk, 3)}


def perm_pvalue_sign(r, n=2000, seed=7):
    """Null: random ±1 positioning with same magnitude. p = P(perm Sharpe >= actual)."""
    r = r.dropna()
    actual = sharpe(r)
    if not np.isfinite(actual):
        return np.nan
    rng = np.random.default_rng(seed)
    vals = r.values
    cnt = 0
    for _ in range(n):
        flip = rng.choice([-1.0, 1.0], size=len(vals))
        sp = (vals * flip)
        s = sp.mean() / (sp.std() + 1e-12) * np.sqrt(12)
        if s >= actual:
            cnt += 1
    return (cnt + 1) / (n + 1)


def perm_pvalue_xs(miner_p, miner_m, n=500, seed=11, **kw):
    """Null for XS momentum: shuffle asset labels at each formation date."""
    actual = sharpe(xs_momentum(miner_p, miner_m, vol_manage=False, **kw))
    if not np.isfinite(actual):
        return np.nan
    rng = np.random.default_rng(seed)
    cnt = 0
    cols = list(miner_p.columns)
    for _ in range(n):
        # Permute ONLY realized returns: pair ticker T's momentum with another
        # ticker's future return, decoupling ranking from outcome.
        perm_cols = list(rng.permutation(cols))
        mm = miner_m.copy()
        mm.columns = perm_cols          # data under T now relabeled perm(T)
        mm = mm[cols]                    # reorder to canonical label order
        s = sharpe(xs_momentum(miner_p, mm, vol_manage=False, **kw))
        if np.isfinite(s) and s >= actual:
            cnt += 1
    return (cnt + 1) / (n + 1)
