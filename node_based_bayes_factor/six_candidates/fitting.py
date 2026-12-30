"""Set E node model and paired controls from the joint and multiband sanity notebooks."""
import os, csv, json, hashlib, itertools, urllib.request, contextlib, io
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp

from astropy.io import fits

import pandas as pd
from joblib import Parallel, delayed, parallel_config
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

os.environ.setdefault('GBM_DATA_DIR', str(REPO/'node_based_bayes_factor/gbm_data'))
META, LER_DIR = REPO/'data'/'GRB_Two_Band_Analysis', REPO/'data'/'ler_data'

H, R, SMOOTH = 49, 41, 34.0          # height grid, ratio grid, smoothness prior
NODES = [6, 8, 12, 16, 24, 32, 48, 96]
DRAWS = 4096                         # background averaging of the morphology factor
N_COL = 1000                         # curve draws for the colour factor
SIGMA_L, SIGMA_U = 0.05, 0.5         # colour scatter, lensed / unlensed
BW = 2.0                             # population KDE bandwidth (x Scott)


EDGE = {2:(12,27), 3:(27,50), 4:(50,102), 5:(102,294), 6:(294,538)}
band_name = lambda g: f'{EDGE[g[0]][0]}-{EDGE[g[-1]][1]} keV'
TEAL, ORANGE, NAVY = '#087e78', '#cc571d', '#203956'
SEARCH = [Path(os.environ.get('GBM_DATA_DIR', 'gbm_data')), META/'raw', META/'ctime',
          Path('/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs')]

def get_file(row):
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for root in SEARCH:
        if root.is_dir():
            for p in root.rglob(row['name']):
                if digest(p) == row['sha256']:
                    return p
    target = HERE.parent/'gbm_data'/row['name']
    target.parent.mkdir(exist_ok=True)
    print('downloading', row['name'])
    urllib.request.urlretrieve(row['url'], target)
    assert digest(target) == row['sha256'], f'checksum mismatch: {target}'
    return target

def table(name, event):
    with open(META/name) as f:
        return {r['det']: r for r in csv.DictReader(f) if r['event'] == event}

def read_events(event):
    tte, ctime = table('manifest.csv', event), table('calibration.csv', event)
    out = []
    for det in EVENTS[event]['dets']:
        limits = fits.getdata(get_file(ctime[det]), 'EBOUNDS')['E_MIN'][1:7].astype(float)
        with fits.open(get_file(tte[det])) as hdu:
            trig = hdu[0].header['TRIGTIME']
            t = hdu['EVENTS'].data['TIME'].astype(float) - trig
            pha = hdu['EVENTS'].data['PHA'].astype(int)
            eb = hdu['EBOUNDS'].data
            gti = np.c_[hdu['GTI'].data['START']-trig, hdu['GTI'].data['STOP']-trig]
        assert np.array_equal(eb['CHANNEL'], np.arange(128))
        channel = np.searchsorted(limits, .5*(eb['E_MIN']+eb['E_MAX'])[pha], side='right') + 1
        out.append((t, pha, channel, gti))
    return out

def bin_events(events, edges):
    """Columns: live exposure (all detectors), then counts in channels 2-6."""
    out = np.zeros((len(edges)-1, 6))
    for t, pha, channel, gti in events:
        assert any(a <= edges[0] and b >= edges[-1] for a, b in gti), 'data gap'
        keep = (t >= edges[0]) & (t < edges[-1])
        dead = np.histogram(t[keep], edges, weights=np.where(pha[keep]==127, 10.4e-6, 2.6e-6))[0]
        out[:,0] += np.diff(edges) - dead
        for c in range(2, 7):
            out[:,c-1] += np.histogram(t[keep][channel[keep]==c], edges)[0]
    return out

def load_raw(event, refine=1):
    """Subdivide bins without changing the selected windows or physical delay grid."""
    if not isinstance(refine, int) or refine < 1:
        raise ValueError("refine must be a positive integer")
    cfg, events, raw = EVENTS[event], read_events(event), {}
    for ep in range(2):
        edges = cfg['start'] + ep*cfg['delay'] + cfg['dt'] * (np.arange(-12*refine, 204*refine+1) / refine)
        raw['on', ep] = dict(t=.5*(edges[1:]+edges[:-1]), a=bin_events(events, edges))
        times, counts = [], []
        for a, b in cfg['off'][ep]:
            e = np.linspace(a, b, 1+int(np.ceil((b-a)/.25)))
            times.append(.5*(e[1:]+e[:-1])); counts.append(bin_events(events, e))
        raw['off', ep] = dict(t=np.concatenate(times), a=np.vstack(counts))
    return raw

def make_data(event, raw, groups):
    """Data object with one entry per band in `groups`."""
    refine, remainder = divmod(len(raw['on', 0]['t']), 216)
    if remainder or refine < 1 or len(raw['on', 1]['t']) != 216*refine:
        raise ValueError("Unexpected episode window")
    grid = dict(support=192*refine, pad=12*refine, shifts=SHIFTS*refine, nodes=NODES)
    d = dict(dt=EVENTS[event]['dt']/refine, window=192*EVENTS[event]['dt'], grid=grid, delay0=EVENTS[event]['delay'], bands=[band_name(g) for g in groups], on=[], off=[])
    for key in ('on', 'off'):
        for ep in range(2):
            a = raw[key, ep]['a']
            d[key].append(dict(t=raw[key, ep]['t'], E=a[:,0],
                               N=np.array([a[:,[c-1 for c in g]].sum(1) for g in groups])))
    return d

summed = lambda groups: [tuple(c for g in groups for c in g)]   # one band = all of them


groups = [(2,3), (4,), (5,)]
# Use the two-pass 10% spline-threshold windows (consistent with short_grb_node_analysis).
# Original manual windows remain preserved in META/'wide_data/windows.json' and results_manual_windows/.
_spline_win = HERE / 'spline_windows.json'
windows = json.loads((_spline_win if _spline_win.exists() else META/'wide_data/windows.json').read_text())
EVENTS = {}
for name, (start, delay, dt, off1, off2) in windows.items():
    event = 'GRB'+name
    EVENTS[event] = dict(start=start, delay=delay, dt=dt, off=(off1,off2),
                         dets=list(table('manifest.csv',event)))
targets = ['GRB081122A','GRB090717A','GRB110517B','GRB200716C','GRB081126A','GRB210812A']
def fit_background(off, on_t, band, order=1):
    """Poisson maximum likelihood for a polynomial rate. Returns rate(on), rate(off), coefficient covariance."""
    t, E, N = off['t'], off['E'], off['N'][band]
    a, b = t.min(), t.max()
    design = lambda s: np.vander(2*(s-a)/(b-a)-1, order+1, increasing=True)
    X = design(t)
    nll = lambda p: np.inf if np.any(X@p <= 0) else E@(X@p) - N@np.log(X@p)
    p = np.zeros(order+1); p[0] = N.sum()/E.sum()
    for _ in range(100):
        r = X@p
        grad = X.T@(E - N/r)
        step = np.linalg.solve(X.T@((N/r**2)[:,None]*X), grad)
        s = 1.0
        while nll(p - s*step) > nll(p) and s > 1e-8:
            s /= 2
        p = p - s*step
        if np.max(np.abs(s*step)) < 1e-8:
            break
    cov = np.linalg.inv(X.T@((E/(X@p))[:,None]*X))
    rate_on = design(on_t)@p
    assert np.all(rate_on > 0)
    return rate_on, X@p, cov

def backgrounds(d, order=1):
    return [[fit_background(d['off'][ep], d['on'][ep]['t'], b, order)[0]
             for ep in range(2)] for b in range(len(d['bands']))]

def x_grid(H):
    return np.linspace(0., 72., H)

def markov_prior(n, x, smooth=SMOOTH):
    logT = -.5*((x[:,None]-x[None,:])/(smooth/np.sqrt(n)))**2 - .5*(x[None,:]/24.)**2
    logT -= logsumexp(logT, axis=1, keepdims=True)
    logp1 = -.5*(x/10.)**2
    return logp1 - logsumexp(logp1), logT

def segment_loglik(N, E, bg, n, h, r, shift, support=192):
    """Exact Poisson log-likelihood ratio of each spline segment: first[x], middle[j,x,x'], last[x]."""
    m, rem = divmod(support, n)
    H, start = len(h), (len(N) - support)//2 + int(shift)
    if rem or m < 1 or (m > 1 and m % 2) or start < 0 or start + support > len(N):
        raise ValueError("Invalid spline spacing or shift")
    if m == 1:  # Each bin centre coincides with one node.
        sl = slice(start, start + support)
        ll = N[sl,None]*np.log1p(r*h/bg[sl,None]) - E[sl,None]*r*h
        return ll[0], np.broadcast_to(ll[1:,None,:], (n-1,H,H)), np.zeros(H)
    def seg(starts, template):
        idx = np.asarray(starts)[:,None] + np.arange(len(template))
        lg = np.log1p(r*template[None]/bg[idx][:,:,None])
        return np.einsum('sk,skj->sj', N[idx], lg) - r*(E[idx]@template)
    u = ((np.arange(m)+.5)/m)[:,None]
    mid = seg(start + m//2 + m*np.arange(n-1), (1-u)*np.repeat(h,H) + u*np.tile(h,H))
    v = ((np.arange(m//2)+.5)/(m//2))[:,None]
    first = seg([start], v*h)[0]
    last = seg([start+support-m//2], (1-v)*h)[0]
    return first, mid.reshape(n-1,H,H), last

def join(a, b):
    return tuple(x+y for x, y in zip(a, b))

def forward(edges, prior, keep=False):
    first, mid, last = edges
    logp1, logT = prior
    v, messages = first+logp1, []
    for G in mid:
        w = v[:,None] + logT + G
        if keep:
            messages.append(w)
        mx = w.max(0)
        v = mx + np.log(np.exp(w-mx).sum(0))
    return (v+last, messages) if keep else logsumexp(v+last)

def sample_heights(edges, prior, h, size, rng):
    """Exact draws of the node heights from their posterior."""
    end, messages = forward(edges, prior, keep=True)
    def draw(logp):   # logp[states, draws]
        c = np.cumsum(np.exp(logp-logp.max(0)), axis=0)
        return (c < rng.random(logp.shape[1])*c[-1]).sum(0)
    ids = [draw(np.repeat(end[:,None], size, 1))]
    for w in messages[::-1]:
        ids.append(draw(w[:, ids[-1]]))
    return h[np.array(ids[::-1]).T]

def modal_heights(edges, prior, h):
    first, mid, last = edges
    logp1, logT = prior
    v, back = first+logp1, []
    for G in mid:
        w = v[:,None] + logT + G
        back.append(w.argmax(0)); v = w.max(0)
    ids = [int(np.argmax(v+last))]
    for bp in back[::-1]:
        ids.append(int(bp[ids[-1]]))
    return h[ids[::-1]]

def spline(heights, shift=0, grid=None):
    size, pad = (192, 12) if grid is None else (grid['support'], grid['pad'])
    n = len(heights)
    nodes = np.r_[0., (np.arange(n)+.5)*size/n, size] + pad + shift
    return np.interp(np.arange(size+2*pad)+.5, nodes, np.r_[0., heights, 0.])


def log_cell(x):
    """Log trapezoidal weights."""
    d = np.diff(x)
    return np.log(.5*(np.r_[0,d]+np.r_[d,0]))

SHIFTS = np.arange(-12, 13)

def compute_band(on, bg, b, H, R, smooth, grid=None):
    if grid is None:
        grid = dict(nodes=NODES, shifts=SHIFTS, support=192, pad=12)
    nodes, shifts = grid['nodes'], grid['shifts']
    x = x_grid(H); h = x*x
    y = np.linspace(np.log(.1), np.log(2.), R)
    Z1, Z2, ZL = np.empty(len(nodes)), np.empty((len(nodes),len(shifts))), np.empty((len(nodes),R,len(shifts)))
    for k, n in enumerate(nodes):
        prior = markov_prior(n, x, smooth)
        edges = lambda ep, r, s: segment_loglik(on[ep]['N'][b], on[ep]['E'], bg[b][ep], n, h, r, s, grid['support'])
        e1 = edges(0, 1., 0)
        Z1[k] = forward(e1, prior)
        for j, s in enumerate(shifts):
            Z2[k,j] = forward(edges(1, 1., s), prior)
            for i, lny in enumerate(y):
                ZL[k,i,j] = forward(join(e1, edges(1, np.exp(lny), s)), prior)
    return dict(Z1=Z1, Z2=Z2, ZL=ZL)


def morphology(d, H, R):
    """Evidence grids and morphology Bayes factor for a one-band data object."""
    grid = d.get('grid', dict(nodes=NODES, shifts=SHIFTS, support=192, pad=12))
    nodes, shifts = grid['nodes'], grid['shifts']
    bg = backgrounds(d)
    q = compute_band(d['on'], bg, 0, H, R, SMOOTH, grid)
    y = np.linspace(np.log(.1), np.log(2.), R)
    z = dict(d=d, H=H, R=R, smooth=SMOOTH, bg=bg, bands=[q], shifts=shifts, y=y, t=d['delay0']+shifts*d['dt'])
    avg = lambda a: logsumexp(a, axis=0) - np.log(len(nodes))
    z['L'], z['U'] = avg(q['ZL']), avg(q['Z1']) + avg(q['Z2'])
    wt, wy = log_cell(z['t']), log_cell(y)
    z['wL'] = wy[:,None] + wt - np.log(np.ptp(y)) - np.log(np.ptp(z['t']))
    z['wU'] = wt - np.log(np.ptp(z['t']))
    z['lnB'] = logsumexp(z['L']+z['wL']) - logsumexp(z['U']+z['wU'])
    i, j = np.unravel_index((z['L']+z['wL']).argmax(), z['L'].shape)
    z['dt_map'], z['r_map'], z['shift_map'] = z['t'][j], np.exp(y[i]), shifts[j]
    return z

def analyse(d, H, R):
    smooth = SMOOTH
    grid = d.get('grid', dict(nodes=NODES, shifts=SHIFTS, support=192, pad=12))
    nodes, shifts = grid['nodes'], grid['shifts']
    bg = backgrounds(d)
    bands = [compute_band(d['on'], bg, b, H, R, smooth, grid) for b in range(3)]
    avg = lambda a: logsumexp(a, axis=0) - np.log(len(nodes))
    y = np.linspace(np.log(.1), np.log(2.), R)
    z = dict(d=d, H=H, R=R, smooth=smooth, bg=bg, bands=bands, shifts=shifts, y=y, t=d['delay0']+shifts*d['dt'])
    z['L_b'] = [avg(q['ZL']) for q in bands]
    z['U_b'] = [avg(q['Z1']) + avg(q['Z2']) for q in bands]
    z['L'], z['U'] = sum(z['L_b']), sum(z['U_b'])
    wt, wy = log_cell(z['t']), log_cell(y)
    z['wL'] = wy[:,None] + wt - np.log(np.ptp(y)) - np.log(np.ptp(z['t']))
    z['wU'] = wt - np.log(np.ptp(z['t']))
    z['lnB'] = logsumexp(z['L']+z['wL']) - logsumexp(z['U']+z['wU'])
    z['post'] = np.exp(z['L'] + z['wL'] - logsumexp(z['L']+z['wL']))
    i, j = np.unravel_index(z['post'].argmax(), z['post'].shape)
    z['r_map'], z['dt_map'], z['shift_map'] = np.exp(y[i]), z['t'][j], shifts[j]
    return z

def draw_profiles(z, model, logw, draws, rng):
    """Source curves [draw, episode, band, bin] from the posterior under prior weights logw."""
    d, x = z['d'], x_grid(z['H']); h = x*x
    nb = len(d['bands'])
    mass = ((z['L'] if model=='L' else z['U']) + logw).ravel()
    idx = rng.choice(mass.size, draws, p=np.exp(mass-logsumexp(mass)))
    grid = d.get('grid', dict(nodes=NODES, support=192, pad=12))
    nodes = grid['nodes']
    out = np.empty((draws, 2, nb, len(d['on'][0]['t'])))
    def edges(b, n, ep, r, s):
        on = d['on'][ep]
        return segment_loglik(on['N'][b], on['E'], z['bg'][b][ep], n, h, r, s, grid['support'])
    def pick_nodes(logZ, size):
        return rng.choice(len(nodes), size, p=np.exp(logZ-logsumexp(logZ)))
    for flat in np.unique(idx):
        who = np.flatnonzero(idx == flat)
        i, j = np.unravel_index(flat, z['L'].shape) if model=='L' else (None, flat)
        s = z['shifts'][j]
        for b in range(nb):
            q = z['bands'][b]
            if model == 'L':
                ks = pick_nodes(q['ZL'][:,i,j], len(who))
                r = np.exp(z['y'][i])
                for k in np.unique(ks):
                    w, n = who[ks==k], nodes[k]
                    hs = sample_heights(join(edges(b,n,0,1.,0), edges(b,n,1,r,s)), markov_prior(n,x,z['smooth']), h, len(w), rng)
                    out[w,0,b] = [spline(v, grid=grid) for v in hs]
                    out[w,1,b] = [r*spline(v,s, grid=grid) for v in hs]
            else:
                for ep, logZ, sh in ((0, q['Z1'], 0), (1, q['Z2'][:,j], s)):
                    ks = pick_nodes(logZ, len(who))
                    for k in np.unique(ks):
                        w, n = who[ks==k], nodes[k]
                        hs = sample_heights(edges(b,n,ep,1.,sh), markov_prior(n,x,z['smooth']), h, len(w), rng)
                        out[w,ep,b] = [spline(v,sh, grid=grid) for v in hs]
    return out

def background_weights(z, profiles, points=9):
    d, lw = z['d'], np.zeros(len(profiles))
    q, gw = np.polynomial.hermite_e.hermegauss(points)
    v = np.array(list(itertools.product(q, repeat=2)))
    for ep in range(2):
        on, off = d['on'][ep], d['off'][ep]
        for b in range(len(d['bands'])):
            base, fit_off, cov = fit_background(off, on['t'], b)
            a, c = off['t'].min(), off['t'].max()
            design = lambda s: np.c_[np.ones_like(s), 2*(s-a)/(c-a)-1]
            X = design(off['t'])
            p_hat = np.linalg.lstsq(X, fit_off, rcond=None)[0]
            p = p_hat + v@np.linalg.cholesky(cov).T
            rates = p@X.T
            ok = np.all(rates > 0, axis=1)
            ll = np.log(rates[ok]/fit_off)@off['N'][b] - (rates[ok]-fit_off)@off['E']
            logw = np.log(np.outer(gw,gw).ravel()[ok]) + ll + .5*(v[ok]**2).sum(1)
            logw -= logsumexp(logw)
            delta = p[ok]@design(on['t']).T - base
            for s in range(0, len(profiles), 32):
                denom = profiles[s:s+32, ep, b, None, :] + base
                lw[s:s+32] += logsumexp(np.log1p(delta[None]/denom)@on['N'][b] - delta@on['E'] + logw, axis=1)
    return lw

def average_background(z, wL, wU, draws=DRAWS, seed=967):
    rng = np.random.default_rng(seed)
    corr, info, means = {}, {}, {}
    for model, logw in (('L',wL), ('U',wU)):
        prof = draw_profiles(z, model, logw, draws, rng)
        lw = background_weights(z, prof)
        corr[model] = logsumexp(lw) - np.log(draws)
        p = np.exp(lw-logsumexp(lw))
        info[model] = 1/np.sum(p**2)
        means[model] = np.einsum('i,i...->...', p, prof)
        print(f'  {model}: correction {corr[model]:+.3f}, effective draws {info[model]:.0f}/{draws}')
    return dict(delta=corr['L']-corr['U'], ess=info, mean=means)

H3 = np.array([[1,-1,0], [1,1,-2]]) / np.sqrt([[2],[6]])      # log-ratio coordinates
G = 201                                                       # grid points per coordinate

def window_counts(raw, groups, z):
    """Band counts M, background B and its variance, in the source window of each episode."""
    d = make_data(z['event'], raw, groups)
    M, B, V, mask = np.empty((2,3)), np.empty((2,3)), np.empty((2,3)), []
    for ep in range(2):
        shift = z['shift_map'] if ep else 0
        grid = d.get('grid', dict(pad=12, support=192))
        start = grid['pad'] + shift
        m = np.zeros(len(d['on'][ep]['t']), bool)
        m[start:start+grid['support']] = True
        mask.append(m)
        on, off = d['on'][ep], d['off'][ep]
        a, c = off['t'].min(), off['t'].max()
        g = np.array([on['E'][m].sum(), (on['E']*(2*(on['t']-a)/(c-a)-1))[m].sum()])
        for b in range(3):
            rate, _, cov = fit_background(off, on['t'], b)
            M[ep,b] = on['N'][b][m].sum()
            B[ep,b] = (on['E']*rate)[m].sum()
            V[ep,b] = g@cov@g
    return M, B, V

def colour_grid(M, B):
    c_hat = np.clip(M-B, .02*np.abs(M-B).sum(1, keepdims=True), None)
    z_hat = np.log(c_hat/c_hat.sum(1, keepdims=True)) @ H3.T
    centre = z_hat.mean(0)
    half = np.abs(z_hat[1]-z_hat[0]).max()/2 + 4.0
    axes = [np.linspace(c-half, c+half, G) for c in centre]
    Z1, Z2 = np.meshgrid(*axes, indexing='ij')
    logc = np.stack([Z1.ravel(), Z2.ravel()], 1) @ H3
    logc -= logsumexp(logc, axis=1, keepdims=True)
    return dict(c=np.exp(logc), logprior=logc.sum(1), axes=axes)

def log_C(grid, M, S, B, sigmas):
    """ln C(sigma) for each sigma, for one draw of source counts S[ep] and background B[ep,b]."""
    lp = []
    for ep in range(2):
        p = (B[ep] + S[ep]*grid['c'])/(B[ep].sum() + S[ep])
        lp.append(np.log(p) @ M[ep] - M[ep] @ np.log(M[ep]/M[ep].sum()))
    lp[0] = lp[0] + grid['logprior']
    top = [v.max() for v in lp]
    A, Bm = (np.exp(v-m).reshape(G,G) for v, m in zip(lp, top))
    out = {}
    for s in sigmas:
        if s == 0:
            val = np.sum(A*Bm)
        else:
            K = []
            for x in grid['axes']:
                h = x[1]-x[0]
                assert s > .7*h, 'sigma too small for the grid'
                K.append(np.exp(-.5*((x[:,None]-x[None,:])/s)**2)*h/(s*np.sqrt(2*np.pi)))
            val = np.sum(A*(K[0] @ Bm @ K[1].T))
        out[s] = np.log(val) + sum(top)
    return out

def colour_factor(z, raw, groups, wL, wU, sigmas, seed=5, N_COL=N_COL):
    """ln of <C> over morphology draws, for both models, and the plug-in value."""
    M, B, V = window_counts(raw, groups, z)
    grid = colour_grid(M, B)
    E = [z['d']['on'][ep]['E'] for ep in range(2)]
    out = {}
    for model, logw in (('L', wL), ('U', wU)):
        rng = np.random.default_rng(seed)
        prof = draw_profiles(z, model, logw, N_COL, rng)
        S = np.stack([prof[:,ep,0] @ E[ep] for ep in range(2)], 1)
        Bd = np.maximum(rng.normal(B, np.sqrt(V), size=(N_COL,2,3)), 1.)
        vals = [log_C(grid, M, S[k], Bd[k], sigmas) for k in range(N_COL)]
        joint = {s: logsumexp([v[s] for v in vals]) - np.log(N_COL) for s in sigmas}
        plug = log_C(grid, M, S.mean(0), B, sigmas)
        w = np.array([v[SIGMA_L if model=='L' else SIGMA_U] for v in vals]); w = np.exp(w-logsumexp(w))
        out[model] = dict(joint=joint, plug=plug, ess=1/np.sum(w**2))
    return out

lnB_col = lambda c, sL, sU, kind='joint': c['L'][kind][sL] - c['U'][kind][sU]

def recover(event, raw, seed, heights, ratios, draws, colours):
    d = make_data(event, raw, groups)
    z = morphology(make_data(event, raw, summed(groups)), heights, ratios)
    z['event'] = event
    with contextlib.redirect_stdout(io.StringIO()):
        a = average_background(z, z['wL'], z['wU'], draws=draws, seed=seed)
    c = colour_factor(z, raw, groups, z['wL'], z['wU'], [SIGMA_L,SIGMA_U], seed=seed+1, N_COL=colours)
    colour = lnB_col(c, SIGMA_L, SIGMA_U)
    morph = z['lnB'] + a['delta']
    multi = analyse(d, heights, ratios)
    with contextlib.redirect_stdout(io.StringIO()):
        b = average_background(multi, multi['wL'], multi['wU'], draws=draws, seed=seed+2)
    return dict(morph=morph, colour=colour, joint=morph+colour, multiband=multi['lnB']+b['delta'],
                delay=z['dt_map'], ratio=z['r_map'], multi_delay=multi['dt_map'], multi_ratio=multi['r_map'],
                ess_bg=min(a['ess'].values()), ess_col=min(v['ess'] for v in c.values()),
                ess_multi=min(b['ess'].values()), fixed=multi['lnB'], morph_fixed=z['lnB'])

def independent_fit(event, ep, b, data, bg):
    grid = data[event]['grid']
    on = data[event]['on'][ep]
    x = x_grid(49)
    best = -np.inf
    for n in grid['nodes']:
        prior = markov_prior(n, x)
        for shift in (grid['shifts'] if ep else [0]):
            edges = segment_loglik(on['N'][b], on['E'], bg[event][b][ep], n, x*x, 1., shift, grid['support'])
            score = forward(edges, prior)
            if score > best:
                best = score
                curve = spline(modal_heights(edges, prior, x*x), shift, grid)
    return curve


def prepare(refine=1):
    raw = {e:load_raw(e, refine=refine) for e in EVENTS}
    data = {e:make_data(e,raw[e],groups) for e in EVENTS}
    bg = {e:backgrounds(data[e]) for e in EVENTS}
    templates = {}
    for e in EVENTS:
        for ep in (0,1):
            templates[e,ep] = np.array([independent_fit(e,ep,b,data,bg) for b in range(3)])
    return raw,data,bg,templates

def observed(event,raw):
    joint = morphology(make_data(event,raw,summed(groups)), H, R)
    joint['event'] = event
    multi = analyse(make_data(event,raw,groups), H, R)
    return joint,multi

def source_pair(event, donor, data, templates):
    first, second = templates[event,0], templates[event,1]
    peak = lambda s: s.sum(0).argmax()
    shift = peak(second)-peak(first)
    # Different subpeaks dominate GRB110517B. Keep the copy inside the delay grid.
    shifts = data[event]['grid']['shifts']
    if abs(shift) <= max(shifts):
        shift = shifts[np.argmin(abs(shifts - shift))]
    else:
        shift = 0
    pulse_event, ep = donor or (event,0)
    pulse = templates[pulse_event,ep]
    width = data[pulse_event]['dt']
    dt = data[event]['dt']
    t = (np.arange(pulse.shape[1]+1)-peak(pulse)-.5)*width
    edges = (np.arange(first.shape[1]+1)-peak(first)-shift-.5)*dt
    cumulative = np.c_[np.zeros(3),pulse.cumsum(1)]*width
    shifted = np.array([np.diff(np.interp(edges,t,row))/dt for row in cumulative])
    retained = shifted.sum()*dt/(pulse.sum()*width)
    E = data[event]['on'][1]['E']
    scale = (second @ E).sum()/(shifted @ E).sum()
    if donor is None:
        assert np.allclose(shifted,np.roll(first,shift,axis=1))
    assert np.isclose((scale*shifted @ E).sum(),(second @ E).sum())
    return first,scale*shifted,retained,shift,scale

def trials(event, prepared):
    raw,data,bg,templates = prepared
    yield 'data','observed',967,1.,raw[event]
    donors = [key for key in templates if key[0]!=event]
    for i,donor in enumerate(donors):
        seed = 41000+100*targets.index(event)+i
        for kind,key in [('copy',None),('donor',donor)]:
            rng = np.random.default_rng(seed)
            first,second,retained,shift,scale = source_pair(event,key,data,templates)
            sim = raw[event].copy()
            for ep,curve in enumerate((first,second)):
                on = data[event]['on'][ep]
                a = np.zeros((len(on['t']),6))
                a[:,0] = on['E']
                for b,g in enumerate(groups):
                    a[:,g[0]-1] = rng.poisson(on['E']*(bg[event][b][ep]+curve[b]))
                sim['on',ep] = dict(t=on['t'],a=a)
            yield kind,f'{donor[0]} ep{donor[1]+1}',seed,retained,sim

def pilot_fit(event, kind, donor, seed, retained, raw):
    result = recover(event,raw,seed+1000,25,21,512,128)
    return dict(event=event,kind=kind,donor=donor,seed=seed,retained=retained,**result)

def sanity(event,prepared):
    with parallel_config(backend='loky',inner_max_num_threads=1):
        rows = Parallel(n_jobs=6)(delayed(pilot_fit)(event,*trial)
                                  for trial in trials(event,prepared))
    return pd.DataFrame(rows)

def false_alarms(scores):
    records = []
    for event,d in scores.groupby('event'):
        obs = d[d.kind=='data'].iloc[0]
        copies = d[d.kind=='copy'].set_index('seed').sort_index()
        donors = d[d.kind=='donor'].set_index('seed').sort_index()
        assert len(d)==21 and len(copies)==len(donors)==10
        assert copies.donor.equals(donors.donor) and donors.donor.nunique()==10
        assert not donors.donor.str.startswith(event).any()
        for method in ['joint','multiband']:
            x,y = copies[method],donors[method]
            assert np.isfinite([x,y]).all() and np.isfinite(obs[method])
            records.append(dict(event=event,method=method,observed=obs[method],
                                copy_median=x.median(),donor_median=y.median(),
                                copy_wins=int((x>y).sum()),positive_donors=int((y>0).sum()),
                                false_alarms=int((y>=obs[method]).sum()),trials=len(y)))
    return pd.DataFrame(records)

def plot_checks(scores):
    fig,axes = plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout='constrained')
    donor = scores[scores.kind=='donor'].sort_values('seed')
    copy = scores[scores.kind=='copy'].sort_values('seed')
    y = np.arange(len(donor))
    for ax,method in zip(axes,['joint','multiband']):
        ax.axvline(scores[scores.kind=='data'][method].iloc[0],color=NAVY,ls='--',label='Observed')
        ax.hlines(y,donor[method],copy[method],color='#ccd4df',lw=1)
        ax.scatter(donor[method],y,color=ORANGE,s=18,label='Donor')
        ax.scatter(copy[method],y,color=TEAL,s=18,label='Copy')
        ax.set_yticks(y,donor.donor.str.replace('GRB',''))
        ax.set_xscale('symlog',linthresh=10)
        ax.set_xlabel('ln BLU (light curve)')
        ax.set_title(method.capitalize())
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.09),ncol=3,frameon=False)
    plt.show()
