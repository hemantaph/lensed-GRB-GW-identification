"""Shared utilities for node-based joint and multiband short-GRB lensing analysis."""
from __future__ import annotations

import itertools
import json
import os
from collections import deque
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2, gaussian_kde

REPO = Path('/Users/phurailatpamhemantakumar/phd/mypackages/lensed-GRB-GW-identification')
LER_DIR = REPO / 'data' / 'ler_data'
SSD_DATA = Path(os.environ.get(
    'GRB_SSD_DATA',
    '/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data',
))
CAT_DIR = SSD_DATA / 'FERMIGBRST_2026-12-10'
BANK_DIR = SSD_DATA / 'single_trigger_template_bank'
MAP_DIR = SSD_DATA / 'sky_maps'
OUT_DIR = REPO / 'short_grb_node_analysis'

# Pre-registered, defendable energy bands (calibrated PHA midpoints, matching Zhao et al. Fig. 7
# and keeping the standard GBM 50-300 keV short-GRB range as the upper two bands).
BANDS = [(10.0, 50.0), (50.0, 100.0), (100.0, 300.0)]
BAND_NAMES = ['10-50 keV', '50-100 keV', '100-300 keV']

# Defaults for the separate long-GRB fit, which supplies its own binned arrays.
NODES = [6, 8, 12, 16, 24, 32, 48, 96]
SHIFTS = np.arange(-12, 13)
SMOOTH = 34.0
X_MAX = 120.0            # h = x^2 up to 14,400 c/s/det (covers bright short GRBs)
R_MIN, R_MAX = 0.05, 5.0
SIGMA_L, SIGMA_U = 0.05, 0.5
H3 = np.array([[1, -1, 0], [1, 1, -2]], dtype=float) / np.sqrt([[2.0], [6.0]])
COLOUR_G = 161

NSIDE = 128
NPIX = hp.nside2npix(NSIDE)
_NEIGH = None


def _get_neigh():
    global _NEIGH
    if _NEIGH is None:
        _NEIGH = hp.get_all_neighbours(NSIDE, np.arange(NPIX), nest=False)
    return _NEIGH


# ---------------------------------------------------------------------------
# Population model (LeR detectable 2-image short-GRB distribution)
# ---------------------------------------------------------------------------

def load_population():
    with (LER_DIR / 'n_lensed_param_detectable_powerlaw_60_600sigma.json').open() as f:
        sim = json.load(f)
    detected = np.asarray(sim['pdet_net']) == 1
    two = detected.sum(axis=1) == 2
    mask = detected[two]
    times = np.asarray(sim['time_delays'], float)[two][mask].reshape(-1, 2)
    mu = np.asarray(sim['magnifications'], float)[two][mask].reshape(-1, 2)
    order = np.argsort(times, axis=1)
    times = np.take_along_axis(times, order, axis=1)
    mu = np.take_along_axis(mu, order, axis=1)
    delay_days = (times[:, 1] - times[:, 0]) / 86400.0
    ratio = np.abs(mu[:, 1] / mu[:, 0])
    log_dt, log_r = np.log(delay_days), np.log(ratio)
    kde_joint = gaussian_kde(np.vstack([log_dt, log_r]), bw_method=lambda k: 2.0 * k.scotts_factor())
    kde_td = gaussian_kde(log_dt, bw_method=kde_joint.factor)
    return dict(kde_joint=kde_joint, kde_td=kde_td)


# The 90th-percentile delay cut screens candidates only. Normalize both
# hypotheses over the full one-year observing interval.
OBSERVATION_DAYS = 365.25

def one_year_timing(delay_days):
    t = np.asarray(delay_days, dtype=float)
    T = OBSERVATION_DAYS
    if not np.all((t > 0) & (t < T)):
        raise ValueError("Trigger separations must lie within one Julian year.")

    sim = json.loads((LER_DIR / 'n_lensed_param_detectable_powerlaw_60_600sigma.json').read_text())
    n = (np.asarray(sim['pdet_net']) == 1).sum(axis=1)
    rate_l = json.loads((LER_DIR / 'meta_lensed_powerlaw_60_600sigma.json').read_text())['total_rate'][-1]
    rate_u = json.loads((LER_DIR / 'meta_unlensed_powerlaw.json').read_text())['total_rate'][-1]
    rate_l2 = rate_l * (n == 2).sum() / (n >= 2).sum()

    kde = load_population()['kde_td']
    # Integrate in log days. The common survey-edge factor cancels at fixed t.
    I_L = quad(lambda x: (T - np.exp(x))*kde([x])[0], -np.inf, np.log(T))[0]
    I_U = T**2 / 2
    density = kde(np.log(t)) / t
    B_time = density * I_U / I_L
    prior = 365.25 * rate_l2 / (rate_u + 2 * rate_l2)**2 * I_L / I_U
    return B_time, prior


def cond_ratio_logprior(pop, delay_days: float, y: np.ndarray) -> np.ndarray:
    """Conditional log p_L(y = ln r | delay_days) normalized over the trapezoidal grid y."""
    pts = np.vstack([np.full_like(y, np.log(delay_days)), y])
    lp = pop['kde_joint'].logpdf(pts)
    lw = lp + log_cell(y)
    return lw - logsumexp(lw)


# ---------------------------------------------------------------------------
# Sky-map loading and degenerate multi-lobe overlap handling
# ---------------------------------------------------------------------------

def load_map_ring128(event: str, manifest: pd.DataFrame) -> tuple[np.ndarray, str]:
    row = manifest.loc[event]
    path = MAP_DIR / row['filename']
    with fits.open(path, memmap=False) as hdus:
        hdr = hdus[1].header
        ordering = str(hdr.get('ORDERING', '')).strip().upper()
        if ordering == 'NUNIQ':
            data = hdus[1].data
            uniq = np.asarray(data['UNIQ'], dtype=np.int64)
            probdens = np.maximum(np.asarray(data['PROBDENSITY'], dtype=float), 0.0)
            out_nest = np.zeros(NPIX, dtype=float)
            level = (np.floor(np.log2(uniq // 4)).astype(int)) // 2
            ipix = uniq - 4 * (4 ** level)
            mass = probdens * (4.0 * np.pi / (12.0 * (4 ** level)))
            for lv in np.unique(level):
                m = level == lv
                if lv <= 7:
                    shift = 2 * (7 - lv)
                    mult = 1 << shift
                    for s, val in zip(ipix[m] << shift, mass[m] / mult):
                        out_nest[s:s + mult] += val
                else:
                    np.add.at(out_nest, ipix[m] >> (2 * (lv - 7)), mass[m])
            prob = hp.reorder(out_nest, n2r=True)
        else:
            prob = np.maximum(np.asarray(hdus[1].data['PROBABILITY'], dtype=float).reshape(-1), 0.0)
            if ordering == 'NESTED':
                prob = hp.reorder(prob, n2r=True)
            if len(prob) != NPIX:
                prob = hp.ud_grade(prob, nside_out=NSIDE, power=-2)
    prob = np.maximum(prob, 0.0)
    return prob / prob.sum(), str(row['source'])


def _credible_mask(prob: np.ndarray, level: float = 0.90) -> np.ndarray:
    order = np.argsort(prob)[::-1]
    k = np.searchsorted(np.cumsum(prob[order]), level)
    m = np.zeros(NPIX, dtype=bool)
    m[order[:k + 1]] = True
    return m


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    neigh = _get_neigh()
    visited = np.zeros(NPIX, dtype=bool)
    comps = []
    for p in np.flatnonzero(mask):
        if visited[p]:
            continue
        comp, q = [], deque([int(p)])
        visited[p] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in neigh[:, u]:
                if v >= 0 and mask[v] and not visited[v]:
                    visited[v] = True
                    q.append(int(v))
        comps.append(np.array(comp, dtype=int))
    return comps


def isolate_overlapping_lobe(p1: np.ndarray, p2: np.ndarray, level: float = 0.90, min_mass: float = 0.01):
    """If a map has >=2 disconnected lobes in its 90% CR, select only the lobe(s) overlapping
    the other burst's 90% CR (via Voronoi partition by lobe peaks to preserve tails) and renormalize.
    """
    m1, m2 = _credible_mask(p1, level), _credible_mask(p2, level)
    pix_vecs = np.column_stack(hp.pix2vec(NSIDE, np.arange(NPIX), nest=False))

    def restrict(p, m_self, m_other):
        comps = [c for c in _connected_components(m_self) if p[c].sum() >= min_mass]
        if len(comps) <= 1:
            return p, len(comps), 1.0
        # Identify lobes overlapping the other burst's 90% CR (or highest overlap product if none)
        overlapping = [i for i, c in enumerate(comps) if np.any(m_other[c])]
        if not overlapping:
            return p, len(comps), 1.0
        if len(overlapping) == len(comps):
            return p, len(comps), 1.0
        # Partition full sky by nearest lobe peak so the chosen lobe retains its full tail
        peaks = np.array([c[np.argmax(p[c])] for c in comps])
        dots = pix_vecs @ pix_vecs[peaks].T   # larger dot = closer on sphere
        nearest = np.argmax(dots, axis=1)
        keep = np.isin(nearest, overlapping)
        p_new = np.where(keep, p, 0.0)
        frac = float(p_new.sum())
        if frac <= 0:
            return p, len(comps), 1.0
        return p_new / frac, len(comps), frac

    p1_r, n1, f1 = restrict(p1, m1, m2)
    p2_r, n2, f2 = restrict(p2, m2, m1)
    B_full = float(NPIX * np.sum(p1 * p2))
    B_lobe = float(NPIX * np.sum(p1_r * p2_r))
    return dict(B_sky_full=B_full, B_sky_lobe=B_lobe, n_lobes_1=n1, n_lobes_2=n2,
                lobe_frac_1=f1, lobe_frac_2=f2, lobe_adjusted=(n1 > 1 and f1 < 1.0) or (n2 > 1 and f2 < 1.0))


def compute_sky_table(pairs: pd.DataFrame) -> pd.DataFrame:
    # The upstream sky catalogue can carry timing columns from an older survey.
    pairs = pairs.copy()
    pairs['B_time'], prior = one_year_timing(pairs['delay_days'])
    if not (CAT_DIR/'sky_map_manifest.csv').exists():
        # Reuse sky factors only. Always recompute the timing density and odds.
        key = ['earlier_grb','later_grb']
        sky = pd.read_csv(Path(__file__).with_name('sky_overlaps.csv'), float_precision='round_trip')
        sky = sky[key + ['B_sky_orig','B_sky_used','B_sky_full','B_sky_lobe',
                        'n_lobes_1','n_lobes_2','lobe_frac_1','lobe_frac_2','lobe_adjusted']]
        table = pairs[key+['delay_days','B_time']].merge(sky,on=key,how='left',validate='one_to_one')
        assert table.B_sky_used.notna().all()
        table['prior_odds'] = prior
        table['BLU_time_sky'] = table.B_time * table.B_sky_used
        table['OLU_time_sky'] = table.BLU_time_sky * prior
        return table
    manifest = pd.read_csv(CAT_DIR / 'sky_map_manifest.csv').set_index('event')
    uniq = sorted(set(pairs['earlier_grb']) | set(pairs['later_grb']))
    maps = {g: load_map_ring128(g, manifest)[0] for g in uniq}
    rows = []
    for row in pairs.itertuples():
        info = isolate_overlapping_lobe(maps[row.earlier_grb], maps[row.later_grb])
        B_sky = info['B_sky_lobe'] if info['lobe_adjusted'] else float(row.sky_bayes_factor)
        BLU_ts = float(row.B_time) * B_sky
        OLU_ts = BLU_ts * prior
        rows.append(dict(
            earlier_grb=row.earlier_grb, later_grb=row.later_grb,
            delay_days=float(row.delay_days), B_time=float(row.B_time),
            prior_odds=prior,
            B_sky_orig=float(row.sky_bayes_factor),
            B_sky_used=B_sky,
            BLU_time_sky=BLU_ts, OLU_time_sky=OLU_ts,
            **info,
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Short-GRB TTE data loading and binning
# ---------------------------------------------------------------------------

def load_bank_metadata():
    pairs = pd.read_csv(CAT_DIR / 'GRB_posterior_odds_sky_time.csv')
    idx = pd.read_csv(BANK_DIR / 'index.csv').set_index('trigger')
    tte_files = pd.read_csv(BANK_DIR / 'tte_files.csv')
    return pairs, idx, tte_files


# Equal prior mass at each spacing. Match the old transition scale at W=768 ms.
# Physical spacing prior, restricted to scales resolved by each pair.
SPACING_MS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
STANDARD_DT = .004
ACTIVE_FRAC = .10


def physical_grid(width_ms, dt, base_dt=None):
    """Changing the diagnostic bin width preserves all physical priors."""
    step = round(dt * 1000)
    base = round(1000 * (base_dt or dt))
    if width_ms % (4*base) or 2*base % step or step < 1:
        raise ValueError("Window and resolution do not share a bin grid")
    spacings = [m for m in SPACING_MS if 2*base <= m <= width_ms//2]
    nodes = [width_ms // m for m in spacings]
    assert len(nodes) == len(set(nodes)) and nodes
    return dict(support=width_ms // step, pad=12*base // step,
                shifts=np.arange(-12, 13, 2)*base // step, nodes=nodes,
                spacing_bins=dict(zip(nodes, [m//step for m in spacings])),
                scale=np.sqrt(width_ms / 768))


def common_window(intervals):
    """Union in seconds relative to the two reference times. Output in ms."""
    lo, hi = np.min(intervals, axis=0)[0], np.max(intervals, axis=0)[1]
    step = 4
    while True:
        margin = max(32, 12*step)
        left = int(np.floor((lo*1000+1e-7)/(2*step)))*2*step - margin
        right = int(np.ceil((hi*1000-1e-7)/(2*step)))*2*step + margin
        right += (left-right) % (4*step)
        if right - left <= 256*step:
            return left, right, step
        step *= 2


def independent_interval(on, bg, grid, origin, dt, H=33):
    """Select a single burst without using its partner, delay or flux ratio."""
    x = x_grid(H)
    best = -np.inf
    for n in grid['nodes']:
        prior = markov_prior(n, x, SMOOTH * grid['scale'], grid)
        edges = segment_loglik(on['N'][0], on['E'], bg, n, x*x, 1., 0, grid['support'], grid)
        score = forward(edges, prior)
        if score > best:
            best = score
            profile = spline(modal_heights(edges, prior, x*x), grid=grid)
    mask = profile > ACTIVE_FRAC * profile.max()
    runs = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    if not len(runs):
        runs = [(grid['pad'],grid['pad']+grid['support'])]
    # Reject isolated noise peaks. This is a selection cut, not a detection p-value.
    background = bg * on['E']
    snr = np.array([(on['N'][0,l:r].sum()-background[l:r].sum())
                    / np.sqrt(max(background[l:r].sum(),1)) for l,r in runs])
    keep = np.flatnonzero(snr >= 3.)
    if not len(keep):
        keep = [int(snr.argmax())]
    first, last = runs[keep[0]][0], runs[keep[-1]][1]-1
    return on['t'][first]-origin-dt/2, on['t'][last]-origin+dt/2


def read_trigger_events(bn: str, idx: pd.DataFrame, tte_files: pd.DataFrame):
    row = idx.loc[bn]
    with np.load(BANK_DIR / row['file']) as f:
        detectors = [str(d) for d in f['detectors']]
        bg_intervals = np.asarray(f['bg_intervals_s'], dtype=float)
    sub = tte_files[tte_files['trigger'] == bn].set_index('detector')
    ev_list = []
    for det in detectors:
        path = BANK_DIR / sub.loc[det, 'file']
        with fits.open(path, memmap=False) as hdu:
            trig = float(hdu[0].header['TRIGTIME'])
            t = hdu['EVENTS'].data['TIME'].astype(float) - trig
            pha = hdu['EVENTS'].data['PHA'].astype(int)
            eb = hdu['EBOUNDS'].data
            mid = 0.5 * (eb['E_MIN'].astype(float) + eb['E_MAX'].astype(float))
            ch_e = mid[pha]
            gt = hdu['GTI'].data
            gti = np.column_stack((gt['START'].astype(float) - trig, gt['STOP'].astype(float) - trig))
        # Band label: 0, 1, 2 for BANDS, -1 outside
        band = np.full(len(t), -1, dtype=np.int8)
        for b, (lo, hi) in enumerate(BANDS):
            band[(ch_e >= lo) & (ch_e < hi)] = b
        ev_list.append((t, pha, band, gti))
    return dict(bn=bn, detectors=detectors, t90_start=float(row['t90_start_s']),
                t90=float(row['t90_s']), bg_intervals=bg_intervals, events=ev_list)


def _gti_overlap(edges: np.ndarray, gti: np.ndarray) -> np.ndarray:
    a, b = edges[:-1], edges[1:]
    ov = np.zeros(len(a), dtype=float)
    for s, e in gti:
        ov += np.maximum(0.0, np.minimum(b, e) - np.maximum(a, s))
    return ov


def bin_trigger(trig_data: dict, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (E[nbin], N[3, nbin]) summed over the trigger's selected NaI detectors."""
    nb = len(edges) - 1
    E = np.zeros(nb, dtype=float)
    N = np.zeros((3, nb), dtype=float)
    for t, pha, band, gti in trig_data['events']:
        gti_exp = _gti_overlap(edges, gti)
        keep = (t >= edges[0]) & (t < edges[-1])
        tk, phak, bk = t[keep], pha[keep], band[keep]
        dead = np.histogram(tk, edges, weights=np.where(phak == 127, 10.4e-6, 2.6e-6))[0]
        E += np.maximum(gti_exp - dead, 0.0)
        for b in range(3):
            N[b] += np.histogram(tk[bk == b], edges)[0]
    return E, N


def build_pair_data(ev1_name: str, ev2_name: str, delay_days: float,
                    cache: dict, idx: pd.DataFrame, tte_files: pd.DataFrame,
                    dt: float | None = None, window: float | None = None,
                    bounds: tuple | None = None) -> dict:
    bns = ['bn' + ev1_name[3:], 'bn' + ev2_name[3:]]
    trigs = []
    for bn in bns:
        if bn not in cache:
            cache[bn] = read_trigger_events(bn, idx, tte_files)
        trigs.append(cache[bn])
    peaks = []
    peak_dt = .004

    on_list, off_list = [], []
    for tr in trigs:
        # Center on the 10-300 keV peak within [t90_start - 0.25, t90_start + t90 + 0.25]
        # so asymmetric pulses don't hit the alignment boundary.
        p_lo = tr['t90_start'] - 0.25
        p_hi = tr['t90_start'] + tr['t90'] + 0.25
        p_edges = np.arange(p_lo, p_hi + peak_dt, peak_dt)
        if len(p_edges) >= 3:
            Ep, Np = bin_trigger(tr, p_edges)
            rate_tot = Np.sum(axis=0) / np.maximum(Ep, 1e-6 * peak_dt)
            # 3-bin boxcar smoothing to avoid single-bin noise spikes
            if len(rate_tot) >= 3:
                rate_sm = np.convolve(rate_tot, np.ones(3) / 3.0, mode='same')
            else:
                rate_sm = rate_tot
            center = float(0.5 * (p_edges[1:] + p_edges[:-1])[int(np.argmax(rate_sm))])
        else:
            center = tr['t90_start'] + 0.5 * tr['t90']
        # Stay within T90 so the unshifted support includes the catalogue interval.
        center = np.clip(center, tr['t90_start'], tr['t90_start'] + tr['t90'])
        peaks.append(float(center))

    intervals = np.array([[tr['t90_start'] - peak, tr['t90_start'] + tr['t90'] - peak]
                          for tr, peak in zip(trigs, peaks)])
    if bounds is None:
        # Search the full catalogue intervals with 250 ms of context.
        left = 8*int(np.floor((intervals[:,0].min()*1000-250)/8))
        right = 8*int(np.ceil((intervals[:,1].max()*1000+250)/8))
        right += (left-right) % 16
        wide = build_pair_data(ev1_name, ev2_name, delay_days, cache, idx, tte_files,
                               dt=.004, bounds=(left,right,4))
        active = locate_pair(wide)
        bounds = common_window(active)
    left, right, base = bounds
    if dt is None:
        dt = base/1000
    width_ms = right-left
    if window is not None:
        requested = round(1000*window)
        if requested < width_ms:
            raise ValueError("Diagnostic window must cover the selected window")
        left -= (requested-width_ms)//2
        width_ms = requested
    grid = physical_grid(width_ms, dt, base/1000)
    size, pad = grid['support'], grid['pad']
    for tr, peak in zip(trigs, peaks):
        edges = peak + left/1000 + dt * np.arange(-pad, size+pad+1)
        E_on, N_on = bin_trigger(tr, edges)
        # Guard against rare zero-exposure edge bins
        if np.any(E_on <= 0):
            E_on = np.maximum(E_on, 1e-6 * dt)
        on_list.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E_on, N=N_on))

        # Off-source intervals excluding on-source window +- 0.5 s
        excl_lo, excl_hi = edges[0] - 0.5, edges[-1] + 0.5
        t_off_parts, E_off_parts, N_off_parts = [], [], []
        # Union of valid background intervals clipped to [-25, 60] around trigger
        ivs = tr['bg_intervals']
        if ivs.ndim == 1:
            ivs = ivs.reshape(-1, 2)
        for lo, hi in ivs:
            lo, hi = max(lo, -24.0), min(hi, 60.0)
            segs = []
            if hi <= excl_lo or lo >= excl_hi:
                if hi - lo >= 0.5:
                    segs.append((lo, hi))
            else:
                if excl_lo - lo >= 0.5:
                    segs.append((lo, excl_lo))
                if hi - excl_hi >= 0.5:
                    segs.append((excl_hi, hi))
            for a, b in segs:
                e = np.linspace(a, b, 1 + max(2, int(np.ceil((b - a) / 0.25))))
                Eo, No = bin_trigger(tr, e)
                good = Eo > 0.05 * np.diff(e)
                if good.any():
                    t_off_parts.append(0.5 * (e[1:] + e[:-1])[good])
                    E_off_parts.append(Eo[good])
                    N_off_parts.append(No[:, good])
        if not t_off_parts:
            # Fallback: [-20, excl_lo] and [excl_hi, 30]
            for a, b in [(-20.0, excl_lo), (excl_hi, 30.0)]:
                if b - a >= 1.0:
                    e = np.linspace(a, b, 1 + int(np.ceil((b - a) / 0.25)))
                    Eo, No = bin_trigger(tr, e)
                    good = Eo > 0.05 * np.diff(e)
                    if good.any():
                        t_off_parts.append(0.5 * (e[1:] + e[:-1])[good])
                        E_off_parts.append(Eo[good])
                        N_off_parts.append(No[:, good])
        off_list.append(dict(
            t=np.concatenate(t_off_parts),
            E=np.concatenate(E_off_parts),
            N=np.hstack(N_off_parts),
        ))
    return dict(
        pair=f'{ev1_name} / {ev2_name}',
        earlier=ev1_name, later=ev2_name,
        delay_days=delay_days, dt=dt, grid=grid, window=size*dt,
        base_ms=base, peaks=peaks, intervals=intervals, left=left/1000, right=(left+width_ms)/1000,
        bands=list(BAND_NAMES),
        on=on_list, off=off_list,
    )


def to_summed(d: dict) -> dict:
    out = dict(d)
    out['bands'] = ['10-300 keV']
    out['on'] = [dict(t=x['t'], E=x['E'], N=x['N'].sum(axis=0, keepdims=True)) for x in d['on']]
    out['off'] = [dict(t=x['t'], E=x['E'], N=x['N'].sum(axis=0, keepdims=True)) for x in d['off']]
    return out


# ---------------------------------------------------------------------------
# Background fitting and node-based spline evidence
# ---------------------------------------------------------------------------

def fit_background(off: dict, on_t: np.ndarray, band: int, order: int = 1):
    t, E, N = off['t'], off['E'], off['N'][band]
    a, b = float(t.min()), float(t.max())
    # Use constant background if intervals don't bracket on_t or span is tiny
    if order == 1 and (len(t) < 6 or (b - a) < 2.0 or a > on_t.min() or b < on_t.max()):
        order = 0
    if order == 0:
        r0 = max(float(N.sum() / E.sum()), 1e-6)
        cov = np.array([[r0 / float(E.sum())]])
        return np.full_like(on_t, r0), np.full_like(t, r0), cov, 0

    design = lambda s: np.vander(2.0 * (s - a) / (b - a) - 1.0, 2, increasing=True)
    X = design(t)
    nll = lambda p: np.inf if np.any(X @ p <= 0) else float(E @ (X @ p) - N @ np.log(X @ p))
    p = np.array([max(float(N.sum() / E.sum()), 1e-6), 0.0])
    for _ in range(100):
        r = X @ p
        grad = X.T @ (E - N / r)
        H = X.T @ ((N / r**2)[:, None] * X)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return fit_background(off, on_t, band, order=0)
        s = 1.0
        while nll(p - s * step) > nll(p) and s > 1e-8:
            s /= 2.0
        p = p - s * step
        if np.max(np.abs(s * step)) < 1e-8:
            break
    rate_on = design(on_t) @ p
    rate_off = X @ p
    if np.any(rate_on <= 0) or np.any(rate_off <= 0):
        return fit_background(off, on_t, band, order=0)
    cov = np.linalg.inv(X.T @ ((E / rate_off)[:, None] * X))
    return rate_on, rate_off, cov, 1


def backgrounds(d: dict) -> list[list[np.ndarray]]:
    return [[fit_background(d['off'][ep], d['on'][ep]['t'], b)[0] for ep in range(2)]
            for b in range(len(d['bands']))]


def x_grid(H: int) -> np.ndarray:
    return np.linspace(0.0, X_MAX, H)


def markov_prior(n: int, x: np.ndarray, smooth: float = SMOOTH, grid=None):
    if grid and n > 1 and 'spacing_bins' in grid:
        n = grid['support'] / grid['spacing_bins'][n]
    logT = -0.5 * ((x[:, None] - x[None, :]) / (smooth / np.sqrt(n)))**2 - 0.5 * (x[None, :] / 24.0)**2
    logT -= logsumexp(logT, axis=1, keepdims=True)
    logp1 = -0.5 * (x / 10.0)**2
    return logp1 - logsumexp(logp1), logT


def segment_loglik(N, E, bg, n, h, r, shift, support=192, grid=None):
    m, rem = divmod(support, n)
    if grid and 'spacing_bins' in grid:
        m, rem = grid['spacing_bins'][n], 0
    edge = (support - (n-1)*m) // 2
    H, start = len(h), (len(N) - support)//2 + int(shift)
    if rem or m < 1 or (m > 1 and m % 2) or start < 0 or start + support > len(N):
        raise ValueError("Invalid spline spacing or shift")
    if m == 1:  # Each bin centre coincides with one node.
        sl = slice(start, start + support)
        ll = N[sl,None]*np.log1p(r*h/bg[sl,None]) - E[sl,None]*r*h
        return ll[0], np.broadcast_to(ll[1:,None,:], (n-1,H,H)), np.zeros(H)
    def seg(starts, template):
        idx = np.asarray(starts)[:, None] + np.arange(len(template))
        lg = np.log1p(r * template[None] / bg[idx][:, :, None])
        return np.einsum('sk,skj->sj', N[idx], lg) - r * (E[idx] @ template)
    u = ((np.arange(m) + 0.5) / m)[:, None]
    mid = seg(start + edge + m * np.arange(n - 1), (1 - u) * np.repeat(h, H) + u * np.tile(h, H))
    v = ((np.arange(edge) + 0.5) / edge)[:, None]
    first = seg([start], v * h)[0]
    last = seg([start + support - edge], (1 - v) * h)[0]
    return first, mid.reshape(n - 1, H, H), last


def join(a, b):
    return tuple(x + y for x, y in zip(a, b))


def forward(edges, prior, keep: bool = False):
    first, mid, last = edges
    logp1, logT = prior
    v, messages = first + logp1, []
    for G in mid:
        w = v[:, None] + logT + G
        if keep:
            messages.append(w)
        mx = w.max(0)
        v = mx + np.log(np.exp(w - mx).sum(0))
    return (v + last, messages) if keep else float(logsumexp(v + last))


def sample_heights(edges, prior, h, size, rng):
    end, messages = forward(edges, prior, keep=True)
    def draw(logp):
        c = np.cumsum(np.exp(logp - logp.max(0)), axis=0)
        return (c < rng.random(logp.shape[1]) * c[-1]).sum(0)
    ids = [draw(np.repeat(end[:, None], size, 1))]
    for w in messages[::-1]:
        ids.append(draw(w[:, ids[-1]]))
    return h[np.array(ids[::-1]).T]


def modal_heights(edges, prior, h):
    first, mid, last = edges
    logp1, logT = prior
    v, back = first + logp1, []
    for G in mid:
        w = v[:, None] + logT + G
        back.append(w.argmax(0))
        v = w.max(0)
    ids = [int(np.argmax(v + last))]
    for bp in back[::-1]:
        ids.append(int(bp[ids[-1]]))
    return h[ids[::-1]]


def node_centres(n, grid):
    size = grid['support']
    spacing = grid.get('spacing_bins', {}).get(n, size/n)
    return size/2 + (np.arange(n) - (n-1)/2)*spacing


def spline(heights, shift=0, grid=None):
    size, pad = (192, 12) if grid is None else (grid['support'], grid['pad'])
    n = len(heights)
    nodes = np.r_[0., node_centres(n, grid or {'support': size}), size] + pad + shift
    return np.interp(np.arange(size+2*pad)+.5, nodes, np.r_[0., heights, 0.])


def log_cell(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    return np.log(0.5 * (np.r_[0.0, d] + np.r_[d, 0.0]))


def compute_band(on, bg, b, H, R, smooth=SMOOTH, grid=None):
    if grid is None:
        grid = dict(nodes=NODES, shifts=SHIFTS, support=192, pad=12)
    nodes, shifts = grid['nodes'], grid['shifts']
    x = x_grid(H)
    h = x * x
    y = np.linspace(np.log(R_MIN), np.log(R_MAX), R)
    Z1 = np.empty(len(nodes))
    Z2 = np.empty((len(nodes), len(shifts)))
    ZL = np.empty((len(nodes), R, len(shifts)))
    for k, n in enumerate(nodes):
        prior = markov_prior(n, x, smooth, grid)
        edges = lambda ep, r, s: segment_loglik(on[ep]['N'][b], on[ep]['E'], bg[b][ep], n, h, r, s, grid['support'], grid)
        e1 = edges(0, 1.0, 0)
        Z1[k] = forward(e1, prior)
        for j, s in enumerate(shifts):
            Z2[k, j] = forward(edges(1, 1.0, s), prior)
            for i, lny in enumerate(y):
                ZL[k, i, j] = forward(join(e1, edges(1, np.exp(lny), s)), prior)
    return dict(Z1=Z1, Z2=Z2, ZL=ZL)


def analyse_bands(d: dict, pop: dict, H: int = 33, R: int = 31, smooth: float = SMOOTH) -> dict:
    """Compute evidence grids for 1-band (summed) or 3-band (multiband) data object."""
    grid = d.get('grid', dict(nodes=NODES, shifts=SHIFTS, support=192, pad=12))
    nodes, shifts = grid['nodes'], grid['shifts']
    bg = backgrounds(d)
    smooth *= grid.get('scale', 1.)
    nb = len(d['bands'])
    bands = [compute_band(d['on'], bg, b, H, R, smooth, grid) for b in range(nb)]
    avg = lambda a: logsumexp(a, axis=0) - np.log(len(nodes))
    y = np.linspace(np.log(R_MIN), np.log(R_MAX), R)
    L_b = [avg(q['ZL']) for q in bands]
    U_b = [avg(q['Z1']) + avg(q['Z2']) for q in bands]
    L, U = sum(L_b), sum(U_b)

    # Uniform prior over shift (nuisance trigger alignment) and log-ratio (reference)
    w_shift = np.full(len(shifts), -np.log(len(shifts)))
    wy_flat = log_cell(y) - np.log(np.ptp(y))
    wL_flat = wy_flat[:, None] + w_shift[None, :]
    wU = w_shift

    # Population conditional magnification-ratio prior p_L(ln r | delay_days)
    wy_pop = cond_ratio_logprior(pop, d['delay_days'], y)
    wL_pop = wy_pop[:, None] + w_shift[None, :]

    lnB_flat = float(logsumexp(L + wL_flat) - logsumexp(U + wU))
    lnB_pop = float(logsumexp(L + wL_pop) - logsumexp(U + wU))
    post = np.exp(L + wL_pop - logsumexp(L + wL_pop))
    i, j = np.unravel_index(post.argmax(), post.shape)
    return dict(
        d=d, H=H, R=R, smooth=smooth, bg=bg, bands=bands, shifts=shifts, y=y,
        L_b=L_b, U_b=U_b, L=L, U=U,
        wL_flat=wL_flat, wL_pop=wL_pop, wU=wU,
        lnB_flat=lnB_flat, lnB_pop=lnB_pop,
        r_map=float(np.exp(y[i])), shift_map=int(shifts[j]),
    )


def draw_profiles(z: dict, model: str, logw: np.ndarray, draws: int, rng) -> np.ndarray:
    d, x = z['d'], x_grid(z['H'])
    h = x * x
    nb = len(d['bands'])
    mass = ((z['L'] if model == 'L' else z['U']) + logw).ravel()
    idx = rng.choice(mass.size, draws, p=np.exp(mass - logsumexp(mass)))
    grid = d.get('grid', dict(nodes=NODES, support=192, pad=12))
    nodes = grid['nodes']
    out = np.empty((draws, 2, nb, len(d['on'][0]['t'])))

    def edges(b, n, ep, r, s):
        on = d['on'][ep]
        return segment_loglik(on['N'][b], on['E'], z['bg'][b][ep], n, h, r, s, grid['support'], grid)

    def pick_nodes(logZ, size):
        return rng.choice(len(nodes), size, p=np.exp(logZ - logsumexp(logZ)))

    for flat in np.unique(idx):
        who = np.flatnonzero(idx == flat)
        i, j = np.unravel_index(flat, z['L'].shape) if model == 'L' else (None, flat)
        s = int(z['shifts'][j])
        for b in range(nb):
            q = z['bands'][b]
            if model == 'L':
                ks = pick_nodes(q['ZL'][:, i, j], len(who))
                r = float(np.exp(z['y'][i]))
                for k in np.unique(ks):
                    w, n = who[ks == k], nodes[k]
                    hs = sample_heights(join(edges(b, n, 0, 1.0, 0), edges(b, n, 1, r, s)),
                                        markov_prior(n, x, z['smooth'], grid), h, len(w), rng)
                    out[w, 0, b] = [spline(v, grid=grid) for v in hs]
                    out[w, 1, b] = [r * spline(v, s, grid=grid) for v in hs]
            else:
                for ep, logZ, sh in ((0, q['Z1'], 0), (1, q['Z2'][:, j], s)):
                    ks = pick_nodes(logZ, len(who))
                    for k in np.unique(ks):
                        w, n = who[ks == k], nodes[k]
                        hs = sample_heights(edges(b, n, ep, 1.0, sh),
                                            markov_prior(n, x, z['smooth'], grid), h, len(w), rng)
                        out[w, ep, b] = [spline(v, sh, grid=grid) for v in hs]
    return out


def background_weights(z: dict, profiles: np.ndarray, points: int = 7) -> np.ndarray:
    d, lw = z['d'], np.zeros(len(profiles))
    q, gw = np.polynomial.hermite_e.hermegauss(points)
    v2 = np.array(list(itertools.product(q, repeat=2)))
    for ep in range(2):
        on, off = d['on'][ep], d['off'][ep]
        for b in range(len(d['bands'])):
            base, fit_off, cov, order = fit_background(off, on['t'], b)
            if order == 0:
                p = fit_off[0] + q * np.sqrt(cov[0, 0])
                ok = p > 0
                ll = np.log(p[ok] / fit_off[0]) * off['N'][b].sum() - (p[ok] - fit_off[0]) * off['E'].sum()
                logw = np.log(gw[ok]) + ll + 0.5 * q[ok]**2
                logw -= logsumexp(logw)
                delta = (p[ok] - base[0])[:, None] * np.ones((1, len(on['t'])))
            else:
                a, c = float(off['t'].min()), float(off['t'].max())
                design = lambda s: np.c_[np.ones_like(s), 2.0 * (s - a) / (c - a) - 1.0]
                X = design(off['t'])
                p_hat = np.linalg.lstsq(X, fit_off, rcond=None)[0]
                p = p_hat + v2 @ np.linalg.cholesky(cov).T
                rates = p @ X.T
                ok = np.all(rates > 0, axis=1)
                ll = np.log(rates[ok] / fit_off) @ off['N'][b] - (rates[ok] - fit_off) @ off['E']
                logw = np.log(np.outer(gw, gw).ravel()[ok]) + ll + 0.5 * (v2[ok]**2).sum(1)
                logw -= logsumexp(logw)
                delta = p[ok] @ design(on['t']).T - base
            for s in range(0, len(profiles), 32):
                denom = profiles[s:s + 32, ep, b, None, :] + base
                lw[s:s + 32] += logsumexp(
                    np.log1p(delta[None] / denom) @ on['N'][b] - delta @ on['E'] + logw, axis=1
                )
    return lw


def average_background(z: dict, wL: np.ndarray, wU: np.ndarray, draws: int = 512, seed: int = 967) -> dict:
    rng = np.random.default_rng(seed)
    corr, ess = {}, {}
    for model, logw in (('L', wL), ('U', wU)):
        prof = draw_profiles(z, model, logw, draws, rng)
        lw = background_weights(z, prof)
        corr[model] = float(logsumexp(lw) - np.log(draws))
        p = np.exp(lw - logsumexp(lw))
        ess[model] = float(1.0 / np.sum(p**2))
    return dict(delta=corr['L'] - corr['U'], ess_L=ess['L'], ess_U=ess['U'], ess_min=min(ess.values()))


# ---------------------------------------------------------------------------
# Integrated band-colour factor (joint integral fit)
# ---------------------------------------------------------------------------

def window_counts(d_3band: dict, shift_map: int):
    M, B, V = np.empty((2, 3)), np.empty((2, 3)), np.empty((2, 3))
    for ep in range(2):
        shift = shift_map if ep else 0
        grid = d_3band.get('grid', dict(pad=12, support=192))
        start = grid['pad'] + shift
        m = np.zeros(len(d_3band['on'][ep]['t']), bool)
        m[start:start+grid['support']] = True
        on, off = d_3band['on'][ep], d_3band['off'][ep]
        a, c = float(off['t'].min()), float(off['t'].max())
        g1 = np.array([on['E'][m].sum(), (on['E'] * (2.0 * (on['t'] - a) / (c - a) - 1.0))[m].sum()])
        for b in range(3):
            rate, _, cov, order = fit_background(off, on['t'], b)
            M[ep, b] = on['N'][b][m].sum()
            B[ep, b] = (on['E'] * rate)[m].sum()
            V[ep, b] = float(cov[0, 0] * (on['E'][m].sum()**2)) if order == 0 else float(g1 @ cov @ g1)
    return M, B, V


def colour_grid(M: np.ndarray, B: np.ndarray, G: int = COLOUR_G):
    net = M - B
    tot = np.maximum(np.abs(net).sum(1, keepdims=True), 1.0)
    c_hat = np.clip(net, 0.02 * tot, None)
    z_hat = np.log(c_hat / c_hat.sum(1, keepdims=True)) @ H3.T
    centre = z_hat.mean(0)
    half = float(np.abs(z_hat[1] - z_hat[0]).max()) / 2.0 + 4.0
    axes = [np.linspace(c - half, c + half, G) for c in centre]
    Z1, Z2 = np.meshgrid(*axes, indexing='ij')
    logc = np.stack([Z1.ravel(), Z2.ravel()], 1) @ H3
    logc -= logsumexp(logc, axis=1, keepdims=True)
    return dict(c=np.exp(logc), logprior=logc.sum(1), axes=axes, G=G)


def log_C(grid, M, S, B, sigmas):
    G = grid['G']
    lp = []
    for ep in range(2):
        p = (B[ep] + S[ep] * grid['c']) / (B[ep].sum() + S[ep])
        m_safe = np.maximum(M[ep], 0.0)
        frac = np.where(m_safe > 0, m_safe / max(m_safe.sum(), 1.0), 1.0)
        lp.append(np.log(np.maximum(p, 1e-300)) @ m_safe - m_safe @ np.log(frac))
    lp[0] = lp[0] + grid['logprior']
    top = [float(v.max()) for v in lp]
    A, Bm = (np.exp(v - m).reshape(G, G) for v, m in zip(lp, top))
    out = {}
    for s in sigmas:
        if s == 0:
            val = float(np.sum(A * Bm))
        else:
            K = []
            for x in grid['axes']:
                h = x[1] - x[0]
                K.append(np.exp(-0.5 * ((x[:, None] - x[None, :]) / s)**2) * h / (s * np.sqrt(2.0 * np.pi)))
            val = float(np.sum(A * (K[0] @ Bm @ K[1].T)))
        out[s] = np.log(max(val, 1e-300)) + sum(top)
    return out


def colour_factor(z_morph: dict, d_3band: dict, wL: np.ndarray, wU: np.ndarray,
                  n_col: int = 256, seed: int = 5) -> dict:
    M, B, V = window_counts(d_3band, z_morph['shift_map'])
    grid = colour_grid(M, B)
    E = [z_morph['d']['on'][ep]['E'] for ep in range(2)]
    sigmas = [SIGMA_L, SIGMA_U]
    out = {}
    for model, logw, s_use in (('L', wL, SIGMA_L), ('U', wU, SIGMA_U)):
        rng = np.random.default_rng(seed)
        prof = draw_profiles(z_morph, model, logw, n_col, rng)
        S = np.stack([prof[:, ep, 0] @ E[ep] for ep in range(2)], 1)
        Bd = np.maximum(rng.normal(B, np.sqrt(np.maximum(V, 1e-12)), size=(n_col, 2, 3)), 1e-3)
        vals = [log_C(grid, M, S[k], Bd[k], sigmas) for k in range(n_col)]
        joint = {s: float(logsumexp([v[s] for v in vals]) - np.log(n_col)) for s in sigmas}
        w = np.array([v[s_use] for v in vals])
        w = np.exp(w - logsumexp(w))
        out[model] = dict(joint=joint, ess=float(1.0 / np.sum(w**2)))
    lnB_col = out['L']['joint'][SIGMA_L] - out['U']['joint'][SIGMA_U]
    return dict(lnB_col=float(lnB_col), ess_min=min(out['L']['ess'], out['U']['ess']))


# ---------------------------------------------------------------------------
# Multiband diagnostics: per-band r_b spread + prior-free ML test
# ---------------------------------------------------------------------------

def band_diagnostics(z_multi: dict) -> dict:
    y = z_multi['y']
    r_med, lnB_b = [], []
    for b in range(len(z_multi['d']['bands'])):
        lw = z_multi['L_b'][b] + z_multi['wL_pop']
        p = np.exp(logsumexp(lw, axis=1) - logsumexp(lw))
        r_med.append(float(np.exp(np.interp(0.5, np.cumsum(p), y))))
        lnB_b.append(float(logsumexp(lw) - logsumexp(z_multi['U_b'][b] + z_multi['wU'])))
    return dict(r_b0=r_med[0], r_b1=r_med[1], r_b2=r_med[2],
                r_log_spread=float(np.log(max(r_med)) - np.log(min(r_med))),
                lnB_b0=lnB_b[0], lnB_b1=lnB_b[1], lnB_b2=lnB_b[2])


def ml_test(z_multi: dict, n: int = 16, floor: bool = False):
    d, bg, shift = z_multi['d'], z_multi['bg'], z_multi['shift_map']
    nb = len(d['bands'])
    P = [np.column_stack([spline(v, s, d.get("grid")) for v in np.eye(n)]) for s in (0, shift)]
    opt = dict(maxiter=15000, maxfun=40000, ftol=1e-12, gtol=1e-7)

    def shared(p):
        a, lnr, c = p[:nb * n].reshape(nb, n), p[nb * n], p[nb * n + 1:]
        nll, ga, gr, gc = 0.0, np.zeros((nb, n)), 0.0, np.zeros(nb)
        for b in range(nb):
            for ep in range(2):
                on = d['on'][ep]
                k = np.exp(lnr) if ep else 1.0
                s = k * (P[ep] @ (100.0 * a[b]))
                extra = 100.0 * c[b] if (ep and floor) else 0.0
                lam = bg[b][ep] + s + extra
                if np.any(lam <= 0):
                    return 1e30, np.zeros_like(p)
                nll += float(on['E'] @ (s + extra) - on['N'][b] @ np.log(lam / bg[b][ep]))
                g = on['E'] - on['N'][b] / lam
                ga[b] += 100.0 * k * (P[ep].T @ g)
                if ep:
                    gr += float(g @ s)
                    gc[b] = float(100.0 * g.sum()) if floor else 0.0
        return nll, np.r_[ga.ravel(), gr, gc]

    res = minimize(
        shared, np.r_[np.full(nb * n, 0.5), np.log(z_multi['r_map']), np.zeros(nb)],
        jac=True, method='L-BFGS-B',
        bounds=[(0, None)] * (nb * n) + [(np.log(R_MIN), np.log(R_MAX))] + [(-1, 1)] * nb,
        options=opt,
    )
    indep, ok = 0.0, bool(res.success)
    for ep in range(2):
        for b in range(nb):
            on, B = d['on'][ep], bg[b][ep]
            def single(a):
                s = P[ep] @ (100.0 * a)
                return float(on['E'] @ s - on['N'][b] @ np.log1p(s / B)), 100.0 * (P[ep].T @ (on['E'] - on['N'][b] / (B + s)))
            q = minimize(single, np.full(n, 0.5), jac=True, method='L-BFGS-B', bounds=[(0, None)] * n, options=opt)
            indep += float(q.fun)
            ok &= bool(q.success)
    stat = float(2.0 * (res.fun - indep))
    dof = nb * n - 1 - (nb if floor else 0)
    return stat, dof, float(chi2.sf(max(stat, 0.0), dof)), ok


# ---------------------------------------------------------------------------
# High-level pair evaluation (Joint + optional Multiband)
# ---------------------------------------------------------------------------

def evaluate_joint(d_3band: dict, pop: dict, H: int = 33, R: int = 31,
                   bg_draws: int = 512, col_draws: int = 256, seed: int = 967) -> dict:
    d_sum = to_summed(d_3band)
    z = analyse_bands(d_sum, pop, H=H, R=R)
    bg_avg = average_background(z, z['wL_pop'], z['wU'], draws=bg_draws, seed=seed)
    col = colour_factor(z, d_3band, z['wL_pop'], z['wU'], n_col=col_draws, seed=seed + 1)
    lnB_morph = z['lnB_pop'] + bg_avg['delta']
    lnB_joint = lnB_morph + col['lnB_col']
    return dict(
        lnB_morph_fixed=z['lnB_pop'],
        lnB_morph=lnB_morph,
        lnB_col=col['lnB_col'],
        lnB_joint=lnB_joint,
        r_map_joint=z['r_map'],
        shift_map_joint=z['shift_map'],
        ess_bg_joint=bg_avg['ess_min'],
        ess_col=col['ess_min'],
        z=z,
    )


def evaluate_multiband(d_3band: dict, pop: dict, H: int = 33, R: int = 31,
                       bg_draws: int = 512, seed: int = 967, run_ml: bool = True) -> dict:
    z = analyse_bands(d_3band, pop, H=H, R=R)
    bg_avg = average_background(z, z['wL_pop'], z['wU'], draws=bg_draws, seed=seed)
    bd = band_diagnostics(z)
    out = dict(
        lnB_multi_fixed=z['lnB_pop'],
        lnB_multi=z['lnB_pop'] + bg_avg['delta'],
        bg_delta_multi=bg_avg['delta'],
        r_map_multi=z['r_map'],
        shift_map_multi=z['shift_map'],
        ess_multi=bg_avg['ess_min'],
        **bd,
    )
    if run_ml:
        stat, dof, p, ok = ml_test(z, n=16, floor=False)
        out.update(ml16_stat=stat, ml16_dof=dof, ml16_p=p, ml16_ok=ok)
    return out


# ---------------------------------------------------------------------------
# Independent 3-band template fit + paired donor sanity check
# ---------------------------------------------------------------------------

def fit_independent_3band(d_3band: dict, ep: int, H: int = 33) -> np.ndarray:
    grid = d_3band['grid']
    bg = backgrounds(d_3band)
    on = d_3band['on'][ep]
    x = x_grid(H)
    h = x * x
    curves = []
    for b in range(3):
        best, best_curve = -np.inf, None
        for n in grid['nodes']:
            prior = markov_prior(n, x, SMOOTH * grid['scale'], grid)
            for s in (grid['shifts'] if ep else [0]):
                edges = segment_loglik(on['N'][b], on['E'], bg[b][ep], n, h, 1.0, s, grid['support'], grid)
                sc = forward(edges, prior)
                if sc > best:
                    best = sc
                    best_curve = spline(modal_heights(edges, prior, h), s, grid)
        curves.append(best_curve)
    return np.asarray(curves)


def make_synthetic_pair(target_d: dict, ep1_tmpl: np.ndarray, ep2_target_tmpl: np.ndarray,
                        donor_tmpl: np.ndarray | None, donor_dt: float, seed: int) -> dict:
    """Create a synthetic Poisson pair matching target ep2 expected net counts."""
    rng = np.random.default_rng(seed)
    bg = backgrounds(target_d)
    dt = target_d['dt']
    peak = lambda s: int(s.sum(0).argmax())
    p2 = peak(ep2_target_tmpl)

    if donor_tmpl is None:
        pulse = ep1_tmpl
        width = dt
    else:
        pulse = donor_tmpl
        width = donor_dt

    t_src = (np.arange(pulse.shape[1]+1) - peak(pulse) - 0.5) * width
    edges = (np.arange(ep2_target_tmpl.shape[1]+1) - p2 - 0.5) * dt
    cum = np.c_[np.zeros(3), pulse.cumsum(1)] * width
    shifted = np.array([np.diff(np.interp(edges, t_src, row)) / dt for row in cum])
    E2 = target_d['on'][1]['E']
    denom = float((shifted @ E2).sum())
    target_net2 = float((ep2_target_tmpl @ E2).sum())
    scale = target_net2 / max(denom, 1e-6)
    second = scale * shifted

    d_syn = dict(target_d)
    d_syn['on'] = []
    for ep, curve in enumerate([ep1_tmpl, second]):
        on = target_d['on'][ep]
        N_syn = np.array([rng.poisson(np.maximum(on['E'] * (bg[b][ep] + curve[b]), 1e-9)) for b in range(3)], dtype=float)
        d_syn['on'].append(dict(t=on['t'], E=on['E'], N=N_syn))
    return d_syn


def odds_and_probs(BLU_ts: float, OLU_ts: float, lnB_lc: float) -> dict:
    ln_BLU_tsl = np.log(BLU_ts) + lnB_lc
    ln_OLU_tsl = np.log(OLU_ts) + lnB_lc
    return dict(
        BLU_time_sky_light=float(np.exp(np.clip(ln_BLU_tsl, -700, 700))),
        OLU_time_sky_light=float(np.exp(np.clip(ln_OLU_tsl, -700, 700))),
        ln_OLU_time_sky_light=float(ln_OLU_tsl),
        P_lens=float(expit(ln_OLU_tsl)),
        P_unlensed=float(expit(-ln_OLU_tsl)),
    )


def conditional_profile(data: dict, ratio: float, shift: int, H: int = 33):
    """Modal shared profile at fixed ratio/shift. Returns nodes, heights, node times (s, window-centre frame)."""
    d = to_summed(data)
    grid, dt = d['grid'], d['dt']
    bg = backgrounds(d)[0]
    x = x_grid(H)
    best = None
    for n in grid['nodes']:
        prior = markov_prior(n, x, SMOOTH * grid['scale'], grid)
        seg = [segment_loglik(on['N'][0], on['E'], bg[k], n, x*x, [1, ratio][k], [0, shift][k],
                              grid['support'], grid) for k, on in enumerate(d['on'])]
        joint = join(*seg)
        lz = forward(joint, prior)
        if best is None or lz > best[0]:
            best = (lz, n, modal_heights(joint, prior, x*x))
    _, n, heights = best
    width = grid['support'] * dt
    times = np.r_[-width/2, -width/2 + dt*node_centres(n, grid), width/2]
    return n, heights, times


def locate_pair(data):
    d = to_summed(data)
    bg = backgrounds(d)[0]
    return [independent_interval(on, bg[k], d['grid'], d['peaks'][k], d['dt'])
            for k,on in enumerate(d['on'])]


def evaluate_pair_standard(r: dict, idx, tte, pop, H=33, R=31, bg_draws=512, col_draws=256, seed=967) -> dict:
    """Select each member independently and fit both on their common support."""
    d = build_pair_data(r['earlier_grb'], r['later_grb'], r['delay_days'], {}, idx, tte)
    left_ms, right_ms = round(d['left']*1000), round(d['right']*1000)
    res = evaluate_joint(d, pop, H=H, R=R, bg_draws=bg_draws, col_draws=col_draws, seed=seed)
    op = odds_and_probs(r['BLU_time_sky'], r['OLU_time_sky'], res['lnB_joint'])
    return dict(left_ms=left_ms, right_ms=right_ms, window_s=d['window'], event=d['pair'],
                earlier_grb=r['earlier_grb'], later_grb=r['later_grb'], delay_days=r['delay_days'],
                dt_ms=round(d['dt']*1000), lobe_adjusted=r['lobe_adjusted'], B_sky_used=r['B_sky_used'],
                B_time=r['B_time'], prior_odds=r['prior_odds'], BLU_time_sky=r['BLU_time_sky'],
                OLU_time_sky=r['OLU_time_sky'], lnB_morph=res['lnB_morph'], lnB_col=res['lnB_col'],
                lnB_joint=res['lnB_joint'], r_map_joint=res['r_map_joint'],
                shift_map_joint=res['shift_map_joint'], ess_bg_joint=res['ess_bg_joint'],
                ess_col=res['ess_col'], **op)
