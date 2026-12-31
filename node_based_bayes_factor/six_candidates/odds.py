"""Rate prior and population weighting used in GRB_joint_morphology_colour.ipynb."""
import json, contextlib, io
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import gaussian_kde
from scipy.integrate import quad
from fitting import (LER_DIR, BW, log_cell, groups, SIGMA_L, SIGMA_U,
                     colour_factor, lnB_col, average_background)

def read(name):
    return json.loads((LER_DIR/name).read_text())

lensed = read('n_lensed_param_detectable_powerlaw_60_600sigma.json')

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

# Delays are in seconds. Both hypotheses require two arrivals in one year.
YEAR = 365.25*86400
T_CAT = YEAR
I_U = T_CAT**2 / 2

def lensed_density(bw=BW):
    k = gaussian_kde(np.vstack([np.log(dt_L), np.log(r_L)]), bw_method=lambda s: bw*s.scotts_factor())
    marginal = k.marginal(0)
    I_L = quad(lambda x: (T_CAT - np.exp(x))*marginal([x])[0],
               -np.inf, np.log(T_CAT))[0]
    def logpdf(tt, yy):
        tt, yy = np.broadcast_arrays(tt, yy)
        if not np.all((tt > 0) & (tt < T_CAT)):
            raise ValueError("Delays must lie within the observing year.")
        log_edge = np.log((T_CAT-tt)/I_L)
        return log_edge + k.logpdf(np.vstack([np.log(tt.ravel()), yy.ravel()])).reshape(tt.shape) - np.log(tt)
    return k, logpdf, I_L

kde_L, logp_L, I_L = lensed_density()

def p_U_delay(t):
    """Chronological delay density for two independent uniform arrivals."""
    t = np.atleast_1d(t)
    return np.where((t >= 0) & (t < T_CAT), (T_CAT-t)/I_U, 0.)

R_L2 = float(read('meta_lensed_powerlaw_60_600sigma.json')['total_rate'][-1])*FRAC_TWO
R_U = float(read('meta_unlensed_powerlaw.json')['total_rate'][-1])
PRIOR_ODDS = (R_L2/YEAR)/((R_U+2*R_L2)/YEAR)**2 * I_L/I_U

def population_weights(z, logpdf=logp_L):
    tt, yy = np.meshgrid(z['t'], z['y'])
    wL = logpdf(tt, yy) + log_cell(z['y'])[:,None] + log_cell(z['t'])
    wU = np.log(p_U_delay(z['t'])) + log_cell(z['t'])
    return wL, wU


def time_bf(delay):
    # Integrate over all log ratios using the exact marginal of the joint KDE.
    if not 0 < delay < T_CAT:
        raise ValueError("Delay must lie within the observing year.")
    log_p = kde_L.marginal(0).logpdf([np.log(delay)])[0] - np.log(delay)
    return np.exp(log_p)*I_U/I_L

def evidence(event,raw,fits):
    rows = []
    for method,z in zip(['joint','multiband'],fits):
        wl,wu = population_weights(z)
        row = dict(event=event,method=method,delay=z['dt_map'],ratio=z['r_map'],
                   boundary=abs(z['shift_map'])==max(z['shifts']), B_time=time_bf(z['dt_map']))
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
