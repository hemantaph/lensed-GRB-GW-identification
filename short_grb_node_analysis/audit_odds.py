"""Verify the distinct-trigger joint fits and export the eight columns of Table 1."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.time import Time
from scipy.special import ndtr, expit
from scipy.stats import norm
import short_grb_lib as lib

here = Path(__file__).resolve().parent
def read(name):
    return json.loads((lib.LER_DIR / name).read_text())

# Direct integration of each lognormal delay kernel over the survey window.
ru = read('meta_unlensed_powerlaw.json')['total_rate'][-1]
rl = read('meta_lensed_powerlaw_60_600sigma.json')['total_rate'][-1]
sim = read('n_lensed_param_detectable_powerlaw_60_600sigma.json')
det = np.array(sim['pdet_net']) == 1
n = det.sum(1)
rl2 = rl*(n == 2).sum()/(n >= 2).sum()
times = np.array(sim['time_delays'])[det & (n == 2)[:,None]].reshape(-1,2)
days = np.abs(np.diff(times).ravel())/86400
x = np.log(days)
s = x.std(ddof=1)*2*len(x)**(-1/6)
T = 365.25  # Julian year in days
window = T  # The catalogue selection cut does not enter the normalization.
z = (np.log(window)-x)/s
il = (T*ndtr(z)-np.exp(x+s*s/2)*ndtr(z-s)).mean()
iu = T*window-window**2/2
prior = 365.25*rl2/(ru+2*rl2)**2*il/iu

def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=0)

a = pd.read_csv(here/'all_candidates_joint_results.csv',float_precision='round_trip')
if (lib.CAT_DIR/'GBM_short_flux_limited.csv').exists():
    cat = pd.read_csv(lib.CAT_DIR/'GBM_short_flux_limited.csv').set_index('name')
    t1 = Time(a.earlier_grb.map(cat.trigger_time).tolist())
    t2 = Time(a.later_grb.map(cat.trigger_time).tolist())
    d = (t2-t1).jd
else:
    saved_sky = pd.read_csv(here/'sky_overlaps.csv',float_precision='round_trip')
    d = a[['earlier_grb','later_grb']].merge(saved_sky,how='left',validate='one_to_one').delay_days.to_numpy()
check(d,a.delay_days)
assert np.all((d>0)&(d<window))
f = norm.pdf(np.log(d[:,None]),loc=x,scale=s).mean(1)/d
bt = f*iu/il
check(prior,a.prior_odds)
check(bt,a.B_time)
production_bt, production_prior = lib.one_year_timing(d)
check(bt,production_bt)
check(prior,production_prior)

if (lib.CAT_DIR/'GRB_posterior_odds_sky_time.csv').exists():
    pairs = pd.read_csv(lib.CAT_DIR/'GRB_posterior_odds_sky_time.csv')
    sky = lib.compute_sky_table(pairs)
    assert len(a)==len(pairs)==61
else:
    sky = pd.read_csv(here/'sky_overlaps.csv',float_precision='round_trip')
    assert len(a)==len(sky)==61
check(sky.B_sky_full,sky.B_sky_orig)
a = a.merge(sky[['earlier_grb','later_grb','B_sky_full','B_sky_lobe']],
            on=['earlier_grb','later_grb'],validate='one_to_one',how='left')
bs = a.B_sky_lobe
check(bs,a.B_sky_used)
check(prior*bt*bs,a.OLU_time_sky)
check(a.lnB_morph+a.lnB_col,a.lnB_joint)
check(prior*bt*bs*np.exp(a.lnB_joint),a.OLU_time_sky_light)

# Use the refined joint results only for the five refitted pairs.
lc = a.lnB_joint.copy()
files = sorted(here.glob('top[1-5]_*_summary.json'))
assert len(files)==5
for path in files:
    r = json.loads(path.read_text())
    i, = a.index[a.event==r['event']]
    lc.at[i] = r['lnB_morph']+r['lnB_col']
    check(lc.at[i],r['lnB_joint'])
    check(prior*bt[i]*bs[i]*np.exp(lc.at[i]),r['OLU_tsl_joint'])

log_o = np.log(prior)+np.log(bt)+np.log(bs)+lc
odds = np.exp(log_o)
check(odds,365.25*rl2/(ru+2*rl2)**2*f*bs*np.exp(lc))
saved = pd.read_csv(here/'final_comparison_table.csv',float_precision='round_trip').set_index('event').loc[a.event]
check(odds,saved['OLU time-sky-light'])
check(expit(log_o),saved.P_lens)
check(expit(-log_o),saved.P_unlensed)
table = pd.DataFrame({'event':a.event,'time delay (days)':d,'BLU time':bt,'BLU sky':bs,
                      'BLU light':np.exp(lc),'OLU time-sky-light':odds,
                      'P_lens':expit(log_o),'P_unlensed':expit(-log_o)})
table = table.sort_values('OLU time-sky-light',ascending=False)
table.to_csv(here/'joint_odds_verified.csv',index=False)
print('Prior odds',prior)
print(table.head().to_string(index=False))
print('Max odds with full maps',max(odds*a.B_sky_full/bs))
print('Factors below one', (table[['BLU time','BLU sky','BLU light']]<1).sum())
