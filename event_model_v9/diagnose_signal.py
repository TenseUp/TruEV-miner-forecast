import sys
sys.path.insert(0,'/home/tense/truflation/v9_build')
import event_engine_v9 as ee9
import numpy as np, pandas as pd
from scipy import stats as st

data = ee9.load_daily()
mret_all = data['metal_ret']
cats = ee9.load_catalysts_v9()

# --- BMP on metal SPOT vs SPY (not miner basket) ---
print('=== Pooled metal spot SCAR BMP (short 0-5d) ===')
all_scars_short = []
all_scars_drift = []
for _, row in cats.iterrows():
    metal = row['metal']
    if metal not in mret_all.columns: continue
    mret = mret_all[metal].dropna()
    ar_df = ee9.precompute_ar(mret, data['spy_ret'])
    direction = int(row.get('metal_price_dir',1) or 1)
    for wn, store in [((0,5), all_scars_short), ((0,20), all_scars_drift)]:
        r = ee9.car_from_ar(ar_df, row['event_date'], window=wn)
        if r and np.isfinite(r['scar']):
            store.append(r['scar'] * direction)

for label, scars in [('short 0-5d', all_scars_short), ('drift 0-20d', all_scars_drift)]:
    res = ee9.bmp_test(scars)
    wres = st.wilcoxon(scars, alternative='greater')
    npos = sum(s > 0 for s in scars)
    psign = st.binom_test(npos, len(scars), 0.5, alternative='greater')
    print(f'  {label}: n={len(scars)} pos={npos}  BMP_t={res["bmp_t"]:+.3f} BMP_p={res["bmp_p"]:.4f}  Wilcoxon_p={wres.pvalue:.4f}  Sign_p={psign:.4f}')

# --- supply disruption only ---
supply = ['labor_strike','labor_protest','export_ban','mine_closure','mine_suspension',
          'mine_accident','power_crisis','ESG_halt','nationalization','sanctions',
          'sanctions_risk','royalty_hike','market_halt']
print('\n=== Supply-disruption only ===')
for label, wn in [('short 0-5d',(0,5)), ('drift 0-20d',(0,20))]:
    scars = []
    for _, row in cats[cats['event_type'].isin(supply)].iterrows():
        metal = row['metal']
        if metal not in mret_all.columns: continue
        mret = mret_all[metal].dropna()
        ar_df = ee9.precompute_ar(mret, data['spy_ret'])
        direction = int(row.get('metal_price_dir',1) or 1)
        r = ee9.car_from_ar(ar_df, row['event_date'], window=wn)
        if r and np.isfinite(r['scar']):
            scars.append(r['scar'] * direction)
    res = ee9.bmp_test(scars)
    wres = st.wilcoxon(scars, alternative='greater')
    npos = sum(s > 0 for s in scars)
    psign = st.binom_test(npos, len(scars), 0.5, alternative='greater')
    print(f'  {label}: n={len(scars)} pos={npos}  BMP_t={res["bmp_t"]:+.3f} BMP_p={res["bmp_p"]:.4f}  Wilcoxon_p={wres.pvalue:.4f}  Sign_p={psign:.4f}')

# --- per-metal BMP ---
print('\n=== Per-metal spot BMP (short 0-5d) ===')
for metal in ['copper','nickel','lithium','cobalt','platinum','palladium']:
    if metal not in mret_all.columns: continue
    ar_df = ee9.precompute_ar(mret_all[metal].dropna(), data['spy_ret'])
    scars = []
    for _, row in cats[cats['metal']==metal].iterrows():
        direction = int(row.get('metal_price_dir',1) or 1)
        r = ee9.car_from_ar(ar_df, row['event_date'], window=(0,5))
        if r and np.isfinite(r['scar']):
            scars.append(r['scar'] * direction)
    if len(scars) < 3: continue
    res = ee9.bmp_test(scars)
    wres = st.wilcoxon(scars, alternative='greater') if len(scars) >= 5 else None
    wp = f'{wres.pvalue:.4f}' if wres else '  -  '
    print(f'  {metal:<12} n={len(scars)} BMP_t={res["bmp_t"]:+.3f} BMP_p={res["bmp_p"]:.4f}  Wilcoxon_p={wp}')

# --- nickel standalone is strong: BMP_t~2 already
# Let's check with permutation
print('\n=== Nickel BMP permutation test ===')
ar_ni = ee9.precompute_ar(mret_all['nickel'].dropna(), data['spy_ret'])
ni_scars = []
for _, row in cats[cats['metal']=='nickel'].iterrows():
    direction = int(row.get('metal_price_dir',1) or 1)
    r = ee9.car_from_ar(ar_ni, row['event_date'], window=(0,5))
    if r and np.isfinite(r['scar']):
        ni_scars.append(r['scar'] * direction)
obs_t = np.mean(ni_scars)/(np.std(ni_scars,ddof=1)/np.sqrt(len(ni_scars)))
rng = np.random.default_rng(42)
perm_ts = [np.mean(rng.choice([-1,1],len(ni_scars))*np.abs(ni_scars))/(np.std(ni_scars,ddof=1)/np.sqrt(len(ni_scars))) for _ in range(5000)]
perm_p = np.mean(np.array(perm_ts) >= obs_t)
print(f'  nickel n={len(ni_scars)} obs_t={obs_t:.3f} perm_p={perm_p:.4f}')
