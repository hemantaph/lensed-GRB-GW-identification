"""Rate prior and population weighting used in GRB_joint_morphology_colour.ipynb."""
import json, contextlib, io
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import gaussian_kde, norm
from fitting import (LER_DIR, BW, log_cell, groups, SIGMA_L, SIGMA_U,
                     colour_factor, lnB_col, average_background)

def read(name):
    return json.loads((LER_DIR/name).read_text())

lensed = read('n_lensed_param_detectable_powerlaw_60_600sigma.json')
unlensed = read('n_unlensed_param_detectable_powerlaw.json')

# lensed pairs
flags = np.asarray(lensed['pdet_net'], float) == 1
two = flags.sum(1) == 2
tl = np.asarray(lensed['time_delays'], float)[two][flags[two]].reshape(-1,2)
mu = np.abs(np.asarray(lensed['magnifications'], float))[two][flags[two]].reshape(-1,2)
order = np.argsort(tl, axis=1)
tl, mu = np.take_along_axis(tl,order,1), np.take_along_axis(mu,order,1)
good = np.isfinite(tl).all(1) & np.isfinite(mu).all(1) & (mu>0).all(1) & (tl[:,1]>tl[:,0])
dt_L, r_L = tl[good,1]-tl[good,0], mu[good,1]/mu[good,0]
FRAC_TWO = two.sum()/(flags.sum(1)>=2).sum()

# unlensed pairs, following grb_detection_rate.ipynb (delays kept in seconds)
det = np.asarray(unlensed['pdet_net'], float) == 1
tu = np.asarray(unlensed['geocent_time'], float)[det]
tu.sort()
i, j = np.triu_indices(len(tu), k=1)
chosen = np.random.default_rng(42).choice(len(i), size=5000, replace=False)
i, j = i[chosen], j[chosen]
dt_U = tu[j]-tu[i]
T_CAT = np.ptp(tu)

def lensed_density(bw=BW):
    k = gaussian_kde(np.vstack([np.log(dt_L), np.log(r_L)]), bw_method=lambda s: bw*s.scotts_factor())
    def logpdf(tt, yy):
        tt, yy = np.broadcast_arrays(tt, yy)
        return k.logpdf(np.vstack([np.log(tt.ravel()), yy.ravel()])).reshape(tt.shape) - np.log(tt)
    return k, logpdf

kde_L, logp_L = lensed_density()

h_U = np.std(dt_U)*len(tu)**(-1/5)   # pairs are not independent: use the number of bursts
def p_U_delay(t):
    """Unlensed pair-delay density (per second), KDE reflected at zero."""
    return np.array([np.mean(norm.pdf(s, dt_U, h_U) + norm.pdf(s, -dt_U, h_U)) for s in np.atleast_1d(t)])

R_L2 = float(read('meta_lensed_powerlaw_60_600sigma.json')['total_rate'][-1])*FRAC_TWO
R_U = float(read('meta_unlensed_powerlaw.json')['total_rate'][-1])
YEAR = 365.25*86400
PRIOR_ODDS = 2*(R_L2/YEAR)/((R_U/YEAR)**2*T_CAT)

def population_weights(z, logpdf=logp_L):
    tt, yy = np.meshgrid(z['t'], z['y'])
    wL = logpdf(tt, yy) + log_cell(z['y'])[:,None] + log_cell(z['t'])
    wU = np.log(p_U_delay(z['t'])) + log_cell(z['t'])
    return wL, wU


def time_bf(delay):
    # Integrate over all log ratios using the exact marginal of the joint KDE.
    log_p = kde_L.marginal(0).logpdf([np.log(delay)])[0] - np.log(delay)
    return np.exp(log_p)/p_U_delay(delay)[0]

def evidence(event,raw,fits):
    rows = []
    for method,z in zip(['joint','multiband'],fits):
        wl,wu = population_weights(z)
        row = dict(event=event,method=method,delay=z['dt_map'],ratio=z['r_map'],
                   boundary=abs(z['shift_map'])==12, B_time=time_bf(z['dt_map']))
        for label,a,b,seed in [('LC',z['wL'],z['wU'],967),('pop',wl,wu,968)]:
            with contextlib.redirect_stdout(io.StringIO()):
                bg = average_background(z,a,b,seed=seed)
            lnB = logsumexp(z['L']+a)-logsumexp(z['U']+b)+bg['delta']
            row['ess_bg_'+label] = min(bg['ess'].values())
            if method=='joint':
                colour = colour_factor(z,raw,groups,a,b,[SIGMA_L,SIGMA_U],seed=seed-962)
                row['lnB_morph_'+label] = lnB
                row['lnB_colour_'+label] = lnB_col(colour,SIGMA_L,SIGMA_U)
                lnB = row['lnB_morph_'+label] + row['lnB_colour_'+label]
                row['ess_col_'+label] = min(v['ess'] for v in colour.values())
            row['lnB_'+label] = lnB
        rows.append(row)
    return pd.DataFrame(rows)

columns = ['event','time delay (s)','BLU time-sky','OLU time-sky','BLU light',
           'OLU time-sky-light','P_lens','P_unlensed']

def posterior(fits,sky_bf):
    rows = []
    for r in fits.itertuples():
        bt = sky_bf*r.B_time
        log_b = np.log(sky_bf)+r.lnB_pop
        log_o = log_b+np.log(PRIOR_ODDS)
        # The light-curve diagnostic uses uniform delay and log-ratio priors.
        # The full odds already use the population-weighted fit above.
        morph = np.exp(r.lnB_morph_LC)
        colour = np.exp(r.lnB_colour_LC)
        lc = np.exp(r.lnB_LC)
        if r.method == 'joint':
            np.testing.assert_allclose(morph*colour,lc,rtol=1e-11,atol=0)
        rows.append([r.event,r.delay,bt,bt*PRIOR_ODDS,lc,np.exp(log_o),
                     expit(log_o),expit(-log_o)])
    result = pd.DataFrame(rows,columns=columns,index=fits.method)
    assert np.isfinite(result.iloc[:,1:]).all().all()
    assert np.allclose(result.P_lens+result.P_unlensed,1)
    return result
