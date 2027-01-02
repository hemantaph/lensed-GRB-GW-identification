"""Shared node-based morphology + colour + multi-band Bayesian engine for additional candidates.

Closely follows `node_based_bayes_factor/six_candidates/{fitting,odds,sky}.py` and
`short_grb_node_analysis/short_grb_lib.py`, while supporting:
  - Both single-trigger multi-episode candidates (GBM & BATSE) and repeated-trigger systems.
  - Arbitrary window durations (extending SPACING_MS to long/ultra-long bursts up to 131 s).
  - Configurable X_MAX (so bright bursts like BATSE 3770 or GRB 201104A never saturate the
    spline height ceiling).
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
NODE_DIR = HERE.parent
REPO = NODE_DIR.parent
SIX_DIR = NODE_DIR / 'six_candidates'
SHORT_DIR = REPO / 'short_grb_node_analysis'
GBM_DIR = NODE_DIR / 'gbm_data'
SSD_MULTI = Path(os.environ.get(
    'MULTI_PEAK_DATA_DIR',
    '/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs',
))

for p in (str(SHORT_DIR), str(SIX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import short_grb_lib as shared
from short_grb_lib import (
    markov_prior, segment_loglik, join, forward, sample_heights,
    modal_heights, spline, node_centres,
)
import odds as six_odds
import sky as six_sky

H_DEFAULT = 49
R_DEFAULT = 41
SMOOTH = 34.0
DRAWS_DEFAULT = 4096
N_COL_DEFAULT = 1000
SIGMA_L, SIGMA_U = 0.05, 0.5
H3 = np.array([[1, -1, 0], [1, 1, -2]], dtype=float) / np.sqrt([[2.0], [6.0]])
G_COL = 201

# Extended physical spacing ladder (powers of 2 ms) covering subsecond to ultra-long windows.
SPACING_MS_EXT = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
                  8192, 16384, 32768, 65536, 131072)

EDGE = {2: (12, 27), 3: (27, 50), 4: (50, 102), 5: (102, 294), 6: (294, 538)}
GBM_GROUPS = [(2, 3), (4,), (5,)]
GBM_BAND_NAMES = ['12-50 keV', '50-102 keV', '102-294 keV']

TEAL, ORANGE, NAVY = '#087e78', '#cc571d', '#203956'


def physical_grid_ext(width_ms: int, dt: float, base_dt: float | None = None,
                      max_shift_steps: int = 12) -> dict:
    """Extended version of short_grb_lib.physical_grid supporting subsecond & ultra-long bursts."""
    step = round(dt * 1000)
    base = round(1000 * (base_dt or dt))
    if width_ms % (4 * base) or (2 * base) % step or step < 1:
        raise ValueError(f'Window ({width_ms} ms) and resolution ({step}/{base} ms) do not share a bin grid')
    spacings = [m for m in SPACING_MS_EXT if 2 * base <= m <= width_ms // 2]
    nodes = [width_ms // m for m in spacings]
    assert len(nodes) == len(set(nodes)) and nodes, f'No valid spacings for width={width_ms}, base={base}'
    pad = max_shift_steps * base // step
    shifts = np.arange(-max_shift_steps, max_shift_steps + 1, 2) * base // step
    return dict(
        support=width_ms // step,
        pad=pad,
        shifts=shifts,
        nodes=nodes,
        spacing_bins=dict(zip(nodes, [m // step for m in spacings])),
        scale=np.sqrt(width_ms / 768.0),
    )


def log_cell(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    return np.log(0.5 * (np.r_[0.0, d] + np.r_[d, 0.0]))


def fit_background(off: dict, on_t: np.ndarray, band: int, order: int = 1):
    """Poisson MLE linear (fallback constant) background rate. Returns (rate_on, rate_off, cov, order)."""
    t, E, N = off['t'], off['E'], off['N'][band]
    a, b = float(t.min()), float(t.max())
    if order == 1 and (len(t) < 6 or (b - a) < 0.2 or a > on_t.min() or b < on_t.max()):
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
        H_mat = X.T @ ((N / r**2)[:, None] * X)
        try:
            step = np.linalg.solve(H_mat, grad)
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


def backgrounds(d: dict, order: int = 1):
    return [[fit_background(d['off'][ep], d['on'][ep]['t'], b, order)[0]
             for ep in range(2)] for b in range(len(d['bands']))]


def to_summed(d: dict, band_label: str = 'Total') -> dict:
    out = dict(d)
    out['bands'] = [band_label]
    out['on'] = [dict(t=x['t'], E=x['E'], N=x['N'].sum(axis=0, keepdims=True)) for x in d['on']]
    out['off'] = [dict(t=x['t'], E=x['E'], N=x['N'].sum(axis=0, keepdims=True)) for x in d['off']]
    return out


def compute_band(on, bg, b, H, R, smooth, grid, x_max, r_min=0.1, r_max=2.0):
    """Exact forward recursion over node counts, shifts, and log-ratios (vectorized over R)."""
    nodes, shifts = grid['nodes'], grid['shifts']
    x = np.linspace(0.0, x_max, H)
    h = x * x
    y = np.linspace(np.log(r_min), np.log(r_max), R)
    r_arr = np.exp(y)
    Z1 = np.empty(len(nodes))
    Z2 = np.empty((len(nodes), len(shifts)))
    ZL = np.empty((len(nodes), R, len(shifts)))
    support = grid['support']
    for k, n in enumerate(nodes):
        prior = markov_prior(n, x, smooth, grid)
        logp1, logT = prior
        e1 = segment_loglik(on[0]['N'][b], on[0]['E'], bg[b][0], n, h, 1.0, 0, support, grid)
        Z1[k] = forward(e1, prior)
        # Vectorized forward pass over all R ratios for each shift s
        m = grid['spacing_bins'][n] if 'spacing_bins' in grid else support // n
        edge = (support - (n - 1) * m) // 2
        N2, E2, bg2 = on[1]['N'][b], on[1]['E'], bg[b][1]
        if m == 1:
            for j, s in enumerate(shifts):
                e2_u = segment_loglik(N2, E2, bg2, n, h, 1.0, s, support, grid)
                Z2[k, j] = forward(e2_u, prior)
                for i, rv in enumerate(r_arr):
                    e2 = segment_loglik(N2, E2, bg2, n, h, rv, s, support, grid)
                    ZL[k, i, j] = forward(join(e1, e2), prior)
        else:
            u = ((np.arange(m) + 0.5) / m)[:, None]
            tpl_mid = (1.0 - u) * np.repeat(h, H) + u * np.tile(h, H)   # (m, H*H)
            v_first = ((np.arange(edge) + 0.5) / edge)[:, None] * h     # (edge, H)
            v_last = (1.0 - ((np.arange(edge) + 0.5) / edge)[:, None]) * h
            base_off = (len(N2) - support) // 2
            for j, s in enumerate(shifts):
                e2_u = segment_loglik(N2, E2, bg2, n, h, 1.0, s, support, grid)
                Z2[k, j] = forward(e2_u, prior)
                st = base_off + int(s)
                # Pre-slice N2, E2, bg2 for this shift
                idx_mid = (st + edge + m * np.arange(n - 1))[:, None] + np.arange(m)  # (n-1, m)
                Nm = N2[idx_mid]       # (n-1, m)
                Em = E2[idx_mid]       # (n-1, m)
                Bm = bg2[idx_mid]      # (n-1, m)
                Etpl_mid = (Em @ tpl_mid).reshape(n - 1, H, H)          # (n-1, H, H)
                sl_f = slice(st, st + edge)
                sl_l = slice(st + support - edge, st + support)
                Nf, Ef, Bf = N2[sl_f], E2[sl_f], bg2[sl_f]
                Nl, El, Bl = N2[sl_l], E2[sl_l], bg2[sl_l]
                Etpl_f = Ef @ v_first
                Etpl_l = El @ v_last
                for i, rv in enumerate(r_arr):
                    first2 = Nf @ np.log1p(rv * v_first / Bf[:, None]) - rv * Etpl_f
                    last2 = Nl @ np.log1p(rv * v_last / Bl[:, None]) - rv * Etpl_l
                    # Compute mid2 segment by segment to keep memory tiny & cache-hot
                    v = (e1[0] + first2) + logp1
                    for seg_i in range(n - 1):
                        lg = np.log1p(rv * tpl_mid / Bm[seg_i, :, None])
                        g2 = (Nm[seg_i] @ lg).reshape(H, H) - rv * Etpl_mid[seg_i]
                        w = v[:, None] + logT + e1[1][seg_i] + g2
                        mx = w.max(0)
                        v = mx + np.log(np.exp(w - mx).sum(0))
                    ZL[k, i, j] = float(logsumexp(v + e1[2] + last2))
    return dict(Z1=Z1, Z2=Z2, ZL=ZL)


def fit_morphology(d_sum: dict, H: int = H_DEFAULT, R: int = R_DEFAULT,
                   x_max: float = 72.0, r_min: float = 0.1, r_max: float = 2.0,
                   bg_order: int = 1) -> dict:
    grid = d_sum['grid']
    nodes, shifts = grid['nodes'], grid['shifts']
    bg = backgrounds(d_sum, order=bg_order)
    smooth = SMOOTH * grid['scale']
    q = compute_band(d_sum['on'], bg, 0, H, R, smooth, grid, x_max, r_min, r_max)
    y = np.linspace(np.log(r_min), np.log(r_max), R)
    t_arr = d_sum['delay0'] + shifts * d_sum['dt']
    z = dict(d=d_sum, H=H, R=R, x_max=x_max, smooth=smooth, bg=bg, bg_order=bg_order,
             bands=[q], shifts=shifts, y=y, t=t_arr, r_min=r_min, r_max=r_max)
    avg = lambda a: logsumexp(a, axis=0) - np.log(len(nodes))
    z['L'] = avg(q['ZL'])
    z['U'] = avg(q['Z1']) + avg(q['Z2'])
    wt, wy = log_cell(z['t']), log_cell(y)
    z['wL'] = wy[:, None] + wt - np.log(np.ptp(y)) - np.log(np.ptp(z['t']))
    z['wU'] = wt - np.log(np.ptp(z['t']))
    z['lnB'] = float(logsumexp(z['L'] + z['wL']) - logsumexp(z['U'] + z['wU']))
    i, j = np.unravel_index((z['L'] + z['wL']).argmax(), z['L'].shape)
    z['dt_map'], z['r_map'], z['shift_map'] = float(z['t'][j]), float(np.exp(y[i])), int(shifts[j])
    return z


def fit_multiband(d_multi: dict, H: int = H_DEFAULT, R: int = R_DEFAULT,
                  x_max: float = 72.0, r_min: float = 0.1, r_max: float = 2.0,
                  bg_order: int = 1) -> dict:
    grid = d_multi['grid']
    nodes, shifts = grid['nodes'], grid['shifts']
    bg = backgrounds(d_multi, order=bg_order)
    smooth = SMOOTH * grid['scale']
    nb = len(d_multi['bands'])
    bands = [compute_band(d_multi['on'], bg, b, H, R, smooth, grid, x_max, r_min, r_max)
             for b in range(nb)]
    avg = lambda a: logsumexp(a, axis=0) - np.log(len(nodes))
    y = np.linspace(np.log(r_min), np.log(r_max), R)
    t_arr = d_multi['delay0'] + shifts * d_multi['dt']
    z = dict(d=d_multi, H=H, R=R, x_max=x_max, smooth=smooth, bg=bg, bg_order=bg_order,
             bands=bands, shifts=shifts, y=y, t=t_arr, r_min=r_min, r_max=r_max)
    z['L_b'] = [avg(q['ZL']) for q in bands]
    z['U_b'] = [avg(q['Z1']) + avg(q['Z2']) for q in bands]
    z['L'], z['U'] = sum(z['L_b']), sum(z['U_b'])
    wt, wy = log_cell(z['t']), log_cell(y)
    z['wL'] = wy[:, None] + wt - np.log(np.ptp(y)) - np.log(np.ptp(z['t']))
    z['wU'] = wt - np.log(np.ptp(z['t']))
    z['lnB'] = float(logsumexp(z['L'] + z['wL']) - logsumexp(z['U'] + z['wU']))
    post = np.exp(z['L'] + z['wL'] - logsumexp(z['L'] + z['wL']))
    i, j = np.unravel_index(post.argmax(), post.shape)
    z['r_map'], z['dt_map'], z['shift_map'] = float(np.exp(y[i])), float(z['t'][j]), int(shifts[j])
    return z


def draw_profiles(z: dict, model: str, logw: np.ndarray, draws: int, rng) -> np.ndarray:
    d = z['d']
    x = np.linspace(0.0, z['x_max'], z['H'])
    h = x * x
    nb = len(d['bands'])
    mass = ((z['L'] if model == 'L' else z['U']) + logw).ravel()
    idx = rng.choice(mass.size, draws, p=np.exp(mass - logsumexp(mass)))
    grid = d['grid']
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
                    hs = sample_heights(
                        join(edges(b, n, 0, 1.0, 0), edges(b, n, 1, r, s)),
                        markov_prior(n, x, z['smooth'], grid), h, len(w), rng
                    )
                    out[w, 0, b] = [spline(v, 0, grid=grid) for v in hs]
                    out[w, 1, b] = [r * spline(v, s, grid=grid) for v in hs]
            else:
                for ep, logZ, sh in ((0, q['Z1'], 0), (1, q['Z2'][:, j], s)):
                    ks = pick_nodes(logZ, len(who))
                    for k in np.unique(ks):
                        w, n = who[ks == k], nodes[k]
                        hs = sample_heights(
                            edges(b, n, ep, 1.0, sh),
                            markov_prior(n, x, z['smooth'], grid), h, len(w), rng
                        )
                        out[w, ep, b] = [spline(v, sh, grid=grid) for v in hs]
    return out


def background_weights(z: dict, profiles: np.ndarray, points: int = 9) -> np.ndarray:
    d, lw = z['d'], np.zeros(len(profiles))
    q, gw = np.polynomial.hermite_e.hermegauss(points)
    for ep in range(2):
        on, off = d['on'][ep], d['off'][ep]
        for b in range(len(d['bands'])):
            base, fit_off, cov, used_ord = fit_background(off, on['t'], b, order=z.get('bg_order', 1))
            if used_ord == 0:
                p_hat = np.array([fit_off[0]])
                p = p_hat + q[:, None] * np.sqrt(cov[0, 0])
                ok = p[:, 0] > 0
                rates = np.broadcast_to(p[ok], (ok.sum(), len(off['t'])))
                ll = np.log(rates / fit_off) @ off['N'][b] - (rates - fit_off) @ off['E']
                logw = np.log(gw[ok]) + ll + 0.5 * q[ok]**2
                logw -= logsumexp(logw)
                delta = p[ok, 0][:, None] - base[None, :]
            else:
                v = np.array(list(itertools.product(q, repeat=2)))
                a, c = float(off['t'].min()), float(off['t'].max())
                design = lambda s: np.c_[np.ones_like(s), 2.0 * (s - a) / (c - a) - 1.0]
                X = design(off['t'])
                p_hat = np.linalg.lstsq(X, fit_off, rcond=None)[0]
                p = p_hat + v @ np.linalg.cholesky(cov).T
                rates = p @ X.T
                ok = np.all(rates > 0, axis=1)
                ll = np.log(rates[ok] / fit_off) @ off['N'][b] - (rates[ok] - fit_off) @ off['E']
                logw = np.log(np.outer(gw, gw).ravel()[ok]) + ll + 0.5 * (v[ok]**2).sum(1)
                logw -= logsumexp(logw)
                delta = p[ok] @ design(on['t']).T - base
            for s in range(0, len(profiles), 32):
                denom = profiles[s:s + 32, ep, b, None, :] + base
                lw[s:s + 32] += logsumexp(
                    np.log1p(delta[None] / denom) @ on['N'][b] - delta @ on['E'] + logw,
                    axis=1,
                )
    return lw


def average_background(z: dict, wL: np.ndarray, wU: np.ndarray,
                       draws: int = DRAWS_DEFAULT, seed: int = 967) -> dict:
    rng = np.random.default_rng(seed)
    corr, info, means = {}, {}, {}
    for model, logw in (('L', wL), ('U', wU)):
        prof = draw_profiles(z, model, logw, draws, rng)
        lw = background_weights(z, prof)
        corr[model] = float(logsumexp(lw) - np.log(draws))
        p = np.exp(lw - logsumexp(lw))
        info[model] = float(1.0 / np.sum(p**2))
        means[model] = np.einsum('i,i...->...', p, prof)
    return dict(delta=corr['L'] - corr['U'], ess=info, mean=means)


def window_counts_3band(d_multi: dict, z: dict):
    """Band counts M, background B and its variance in the source window of each episode."""
    grid = d_multi['grid']
    M, B, V = np.empty((2, 3)), np.empty((2, 3)), np.empty((2, 3))
    for ep in range(2):
        shift = z['shift_map'] if ep else 0
        start = grid['pad'] + shift
        m = np.zeros(len(d_multi['on'][ep]['t']), bool)
        m[start:start + grid['support']] = True
        on, off = d_multi['on'][ep], d_multi['off'][ep]
        a, c = float(off['t'].min()), float(off['t'].max())
        for b in range(3):
            rate, _, cov, used_ord = fit_background(off, on['t'], b, order=z.get('bg_order', 1))
            M[ep, b] = on['N'][b][m].sum()
            B[ep, b] = (on['E'] * rate)[m].sum()
            if used_ord == 0:
                V[ep, b] = (on['E'][m].sum()**2) * cov[0, 0]
            else:
                g = np.array([on['E'][m].sum(),
                              (on['E'] * (2.0 * (on['t'] - a) / (c - a) - 1.0))[m].sum()])
                V[ep, b] = g @ cov @ g
    return M, B, V


def colour_grid(M: np.ndarray, B: np.ndarray, sigmas=(SIGMA_L, SIGMA_U)) -> dict:
    c_hat = np.clip(M - B, 0.02 * np.abs(M - B).sum(1, keepdims=True), None)
    z_hat = np.log(c_hat / c_hat.sum(1, keepdims=True)) @ H3.T
    centre = z_hat.mean(0)
    half = np.abs(z_hat[1] - z_hat[0]).max() / 2.0 + 4.0
    axes = [np.linspace(c - half, c + half, G_COL) for c in centre]
    Z1, Z2 = np.meshgrid(*axes, indexing='ij')
    logc = np.stack([Z1.ravel(), Z2.ravel()], 1) @ H3
    logc -= logsumexp(logc, axis=1, keepdims=True)
    kernels = {}
    for s in sigmas:
        if s > 0:
            K = []
            for x in axes:
                h = x[1] - x[0]
                assert s > 0.7 * h, f'sigma={s} too small for grid step h={h}'
                K.append(np.exp(-0.5 * ((x[:, None] - x[None, :]) / s)**2) * h / (s * np.sqrt(2 * np.pi)))
            kernels[s] = K
    return dict(c=np.exp(logc), logprior=logc.sum(1), axes=axes, kernels=kernels)


def log_C(grid: dict, M: np.ndarray, S: np.ndarray, B: np.ndarray, sigmas):
    lp = []
    for ep in range(2):
        p = (B[ep] + S[ep] * grid['c']) / (B[ep].sum() + S[ep])
        m_safe = np.where(M[ep] > 0, M[ep], 1.0)
        lp.append(np.log(p) @ M[ep] - M[ep] @ np.log(m_safe / M[ep].sum()))
    lp[0] = lp[0] + grid['logprior']
    top = [v.max() for v in lp]
    A, Bm = (np.exp(v - m).reshape(G_COL, G_COL) for v, m in zip(lp, top))
    out = {}
    for s in sigmas:
        if s == 0:
            val = np.sum(A * Bm)
        else:
            K = grid['kernels'][s]
            val = np.sum(A * (K[0] @ Bm @ K[1].T))
        out[s] = float(np.log(val) + sum(top))
    return out


def colour_factor(z: dict, d_multi: dict, wL: np.ndarray, wU: np.ndarray,
                  sigmas=(SIGMA_L, SIGMA_U), seed: int = 5, n_col: int = N_COL_DEFAULT) -> dict:
    M, B, V = window_counts_3band(d_multi, z)
    grid = colour_grid(M, B, sigmas=sigmas)
    E = [z['d']['on'][ep]['E'] for ep in range(2)]
    out = {}
    for model, logw in (('L', wL), ('U', wU)):
        rng = np.random.default_rng(seed)
        prof = draw_profiles(z, model, logw, n_col, rng)
        S = np.stack([prof[:, ep, 0] @ E[ep] for ep in range(2)], 1)
        Bd = np.maximum(rng.normal(B, np.sqrt(V), size=(n_col, 2, 3)), 1.0)
        vals = [log_C(grid, M, S[k], Bd[k], sigmas) for k in range(n_col)]
        joint = {s: float(logsumexp([v[s] for v in vals]) - np.log(n_col)) for s in sigmas}
        plug = log_C(grid, M, S.mean(0), B, sigmas)
        w = np.array([v[SIGMA_L if model == 'L' else SIGMA_U] for v in vals])
        w = np.exp(w - logsumexp(w))
        out[model] = dict(joint=joint, plug=plug, ess=float(1.0 / np.sum(w**2)))
    return out


def evaluate_candidate(event: str, d_multi: dict, sky_bf: float | None = None,
                       H: int = H_DEFAULT, R: int = R_DEFAULT, x_max: float = 72.0,
                       r_min: float = 0.1, r_max: float = 2.0, bg_order: int = 1,
                       draws: int = DRAWS_DEFAULT, n_col: int = N_COL_DEFAULT,
                       compute_pop: bool = True, fixed_delay_pop: bool = False):
    """Run both joint (morphology + 3-band colour) and independent 3-band node analyses.

    Parameters
    ----------
    fixed_delay_pop : bool
        If True (for distinct/repeated triggers separated by >> window width), use
        the conditional log-ratio prior p_L(ln r | delay0) with uniform shift prior
        (matching short_grb_lib.py / GRB251115A_GRB251214B), and multiply by
        B_time(delay0). If False (within-trigger), integrate jointly over (dt, y)
        via six_odds.population_weights(z).
    """
    d_sum = to_summed(d_multi, '+'.join(d_multi['bands']))
    z_joint = fit_morphology(d_sum, H=H, R=R, x_max=x_max, r_min=r_min, r_max=r_max, bg_order=bg_order)
    z_multi = fit_multiband(d_multi, H=H, R=R, x_max=x_max, r_min=r_min, r_max=r_max, bg_order=bg_order)

    fit_rows = []
    odds_rows = []

    for method, z in [('joint', z_joint), ('multiband', z_multi)]:
        delay_s = float(z['dt_map'])
        ratio = float(z['r_map'])
        boundary = bool(abs(z['shift_map']) == max(abs(z['shifts'])))
        B_time = float(six_odds.time_bf(delay_s)) if (compute_pop and 0 < delay_s < six_odds.T_CAT) else np.nan

        row = dict(
            event=event, method=method, delay_s=delay_s, ratio=ratio,
            shift_bins=int(z['shift_map']), boundary=boundary,
            x_max=x_max, dt_s=d_multi['dt'], window_s=d_multi['window'],
            B_time=B_time, B_sky=sky_bf if sky_bf is not None else np.nan,
        )

        # Uniform-prior light-curve evidence
        bg_lc = average_background(z, z['wL'], z['wU'], draws=draws, seed=967)
        lnB_morph_lc = float(logsumexp(z['L'] + z['wL']) - logsumexp(z['U'] + z['wU']) + bg_lc['delta'])
        row['ess_bg_LC'] = min(bg_lc['ess'].values())
        if method == 'joint':
            col_lc = colour_factor(z, d_multi, z['wL'], z['wU'], seed=5, n_col=n_col)
            row['lnB_morph_LC'] = lnB_morph_lc
            row['lnB_colour_LC'] = col_lc['L']['joint'][SIGMA_L] - col_lc['U']['joint'][SIGMA_U]
            row['lnB_LC'] = row['lnB_morph_LC'] + row['lnB_colour_LC']
            row['ess_col_LC'] = min(v['ess'] for v in col_lc.values())
        else:
            row['lnB_morph_LC'] = np.nan
            row['lnB_colour_LC'] = np.nan
            row['lnB_LC'] = lnB_morph_lc
            row['ess_col_LC'] = np.nan

        # Population-weighted evidence (reference 1-year LeR short-GRB model)
        if compute_pop and 0 < delay_s < six_odds.T_CAT:
            if fixed_delay_pop:
                # Distinct/repeated trigger: conditional log-ratio prior at delay0, uniform shift prior
                # (matches short_grb_node_analysis/short_grb_lib.py exactly)
                delay_days = d_multi['delay0'] / 86400.0
                pop = shared.load_population()
                lp_r = shared.cond_ratio_logprior(pop, delay_days, z['y'])
                w_shift = np.full(len(z['shifts']), -np.log(len(z['shifts'])))
                wl = lp_r[:, None] + w_shift[None, :]
                wu = w_shift
                bg_pop = average_background(z, wl, wu, draws=draws, seed=968)
                lnB_morph_pop = float(logsumexp(z['L'] + wl) - logsumexp(z['U'] + wu) + bg_pop['delta'])
                row['ess_bg_pop'] = min(bg_pop['ess'].values())
                if method == 'joint':
                    col_pop = colour_factor(z, d_multi, wl, wu, seed=6, n_col=n_col)
                    row['lnB_morph_pop'] = lnB_morph_pop
                    row['lnB_colour_pop'] = col_pop['L']['joint'][SIGMA_L] - col_pop['U']['joint'][SIGMA_U]
                    lnB_lc_pop = row['lnB_morph_pop'] + row['lnB_colour_pop']
                    row['ess_col_pop'] = min(v['ess'] for v in col_pop.values())
                else:
                    row['lnB_morph_pop'] = np.nan
                    row['lnB_colour_pop'] = np.nan
                    lnB_lc_pop = lnB_morph_pop
                    row['ess_col_pop'] = np.nan
                row['lnB_LC_pop'] = lnB_lc_pop
                row['lnB_pop'] = float(np.log(B_time) + lnB_lc_pop)
            else:
                wl, wu = six_odds.population_weights(z)
                bg_pop = average_background(z, wl, wu, draws=draws, seed=968)
                lnB_morph_pop = float(logsumexp(z['L'] + wl) - logsumexp(z['U'] + wu) + bg_pop['delta'])
                row['ess_bg_pop'] = min(bg_pop['ess'].values())
                if method == 'joint':
                    col_pop = colour_factor(z, d_multi, wl, wu, seed=6, n_col=n_col)
                    row['lnB_morph_pop'] = lnB_morph_pop
                    row['lnB_colour_pop'] = col_pop['L']['joint'][SIGMA_L] - col_pop['U']['joint'][SIGMA_U]
                    row['lnB_pop'] = row['lnB_morph_pop'] + row['lnB_colour_pop']
                    row['ess_col_pop'] = min(v['ess'] for v in col_pop.values())
                else:
                    row['lnB_morph_pop'] = np.nan
                    row['lnB_colour_pop'] = np.nan
                    row['lnB_pop'] = lnB_morph_pop
                    row['ess_col_pop'] = np.nan
                row['lnB_LC_pop'] = row['lnB_pop'] - np.log(B_time)
        else:
            row['ess_bg_pop'] = np.nan
            row['lnB_morph_pop'] = np.nan
            row['lnB_colour_pop'] = np.nan
            row['lnB_pop'] = np.nan
            row['lnB_LC_pop'] = np.nan
            row['ess_col_pop'] = np.nan

        fit_rows.append(row)

        if sky_bf is not None and np.isfinite(row['lnB_pop']):
            bt = sky_bf * B_time
            log_o = np.log(sky_bf) + row['lnB_pop'] + np.log(six_odds.PRIOR_ODDS)
            odds_rows.append(dict(
                event=event, method=method,
                time_delay_s=delay_s, ratio=ratio,
                BLU_time=B_time, BLU_sky=sky_bf,
                BLU_time_sky=bt, OLU_time_sky=bt * six_odds.PRIOR_ODDS,
                lnB_LC=row['lnB_LC'], BLU_light=float(np.exp(np.clip(row['lnB_LC'], -700, 700))),
                lnO_time_sky_light=float(log_o),
                OLU_time_sky_light=float(np.exp(np.clip(log_o, -700, 700))),
                P_lens=float(expit(log_o)), P_unlensed=float(expit(-log_o)),
            ))
        else:
            odds_rows.append(dict(
                event=event, method=method,
                time_delay_s=delay_s, ratio=ratio,
                BLU_time=B_time, BLU_sky=sky_bf if sky_bf is not None else np.nan,
                BLU_time_sky=np.nan, OLU_time_sky=np.nan,
                lnB_LC=row['lnB_LC'], BLU_light=float(np.exp(np.clip(row['lnB_LC'], -700, 700))),
                lnO_time_sky_light=np.nan, OLU_time_sky_light=np.nan,
                P_lens=np.nan, P_unlensed=np.nan,
            ))

    return pd.DataFrame(fit_rows), pd.DataFrame(odds_rows), z_joint, z_multi


def modal_shared_curve(z_joint: dict):
    """Return modal shared spline curve for episode 1 and episode 2 at MAP (shift, r)."""
    d = z_joint['d']
    grid = d['grid']
    x = np.linspace(0.0, z_joint['x_max'], z_joint['H'])
    h = x * x
    r, s = z_joint['r_map'], z_joint['shift_map']
    best = -np.inf
    best_heights = None
    best_n = None
    for n in grid['nodes']:
        prior = markov_prior(n, x, z_joint['smooth'], grid)
        e1 = segment_loglik(d['on'][0]['N'][0], d['on'][0]['E'], z_joint['bg'][0][0],
                            n, h, 1.0, 0, grid['support'], grid)
        e2 = segment_loglik(d['on'][1]['N'][0], d['on'][1]['E'], z_joint['bg'][0][1],
                            n, h, r, s, grid['support'], grid)
        J = join(e1, e2)
        sc = forward(J, prior)
        if sc > best:
            best = sc
            best_n = n
            best_heights = modal_heights(J, prior, h)
    c1 = spline(best_heights, 0, grid=grid)
    c2 = r * spline(best_heights, s, grid=grid)
    return c1, c2, best_n


def plot_aligned_fit(title: str, d_multi: dict, z_joint: dict, fit_df: pd.DataFrame,
                     out_path: Path, ep_labels=('Episode 1', 'Episode 2 (shifted & scaled)')):
    """Publication-style aligned light curve, 3-band hardness comparison, and Pearson residuals."""
    d_sum = z_joint['d']
    c1, c2, best_n = modal_shared_curve(z_joint)
    r_map = z_joint['r_map']
    shift = z_joint['shift_map']
    dt = d_sum['dt']
    grid = d_sum['grid']

    on1, on2 = d_sum['on'][0], d_sum['on'][1]
    bg1, bg2 = z_joint['bg'][0][0], z_joint['bg'][0][1]
    t1 = on1['t']
    # Align bin (pad + shift) of Episode 2 directly onto bin (pad) of Episode 1
    # (works identically for both single-trigger and separate-trigger clocks).
    t2_aligned = on2['t'] - (on2['t'][grid['pad'] + shift] - on1['t'][grid['pad']])

    net1 = on1['N'][0] / on1['E'] - bg1
    err1 = np.sqrt(np.maximum(on1['N'][0], 1.0)) / on1['E']
    net2 = (on2['N'][0] / on2['E'] - bg2) / r_map
    err2 = np.sqrt(np.maximum(on2['N'][0], 1.0)) / (on2['E'] * r_map)

    lam1 = (c1 + bg1) * on1['E']
    lam2 = (c2 + bg2) * on2['E']
    res1 = (on1['N'][0] - lam1) / np.sqrt(np.maximum(lam1, 1.0))
    res2 = (on2['N'][0] - lam2) / np.sqrt(np.maximum(lam2, 1.0))

    jrow = fit_df[fit_df['method'] == 'joint'].iloc[0]
    mrow = fit_df[fit_df['method'] == 'multiband'].iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.8), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.4, 1.1, 1.1]),
                             layout='constrained')

    # Panel 1: Aligned summed light curves + modal shared spline
    ax = axes[0]
    ax.axhline(0, color='0.8', lw=0.7)
    ax.step(t1, net1, where='mid', color=TEAL, lw=1.1, label=ep_labels[0])
    ax.step(t2_aligned, net2, where='mid', color=ORANGE, lw=1.1, alpha=0.88,
            label=f'{ep_labels[1]} / {r_map:.2f}')
    ax.plot(t1, c1, color='#111111', lw=1.6, label=f'Modal shared spline (n={best_n})')
    lo_t = t1[grid['pad']] - 0.5 * dt
    hi_t = t1[grid['pad'] + grid['support'] - 1] + 0.5 * dt
    for bnd in (lo_t, hi_t):
        ax.axvline(bnd, color='0.4', ls='--', lw=0.9)
    ax.set_ylabel('Net rate / det (cts/s)')
    subtitle = (f"dt_bin={dt*1000:.0f} ms | delay={z_joint['dt_map']:.3f} s | r={r_map:.3f} | "
                f"lnB_morph={jrow['lnB_morph_LC']:+.2f}, lnB_col={jrow['lnB_colour_LC']:+.2f}, "
                f"lnB_joint={jrow['lnB_LC']:+.2f}, lnB_3band={mrow['lnB_LC']:+.2f}")
    ax.set_title(f'{title}\n{subtitle}', fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)

    # Panel 2: Pearson residuals
    ax = axes[1]
    ax.axhline(0, color='0.6', lw=0.8)
    ax.axhline(2, color='0.85', ls=':', lw=0.8)
    ax.axhline(-2, color='0.85', ls=':', lw=0.8)
    ax.step(t1, res1, where='mid', color=TEAL, lw=0.9, alpha=0.9, label='Ep 1 resid')
    ax.step(t2_aligned, res2, where='mid', color=ORANGE, lw=0.9, alpha=0.85, label='Ep 2 resid')
    for bnd in (lo_t, hi_t):
        ax.axvline(bnd, color='0.4', ls='--', lw=0.9)
    ax.set_ylabel('Pearson resid ($\\sigma$)')
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)

    # Panel 3: Band fractions / net rate in 3 bands (Ep1 vs Ep2/r)
    ax = axes[2]
    M, B, V = window_counts_3band(d_multi, z_joint)
    net_b = np.maximum(M - B, 0.0)
    err_b = np.sqrt(np.maximum(M + V, 1.0))
    frac = net_b / np.maximum(net_b.sum(1, keepdims=True), 1.0)
    ferr = err_b / np.maximum(net_b.sum(1, keepdims=True), 1.0)
    # Plot net count rate in 3 bands as separate mini-bars? Instead show hardness ratio over time
    bg_m = backgrounds(d_multi, order=z_joint.get('bg_order', 1))
    soft1 = d_multi['on'][0]['N'][0] / d_multi['on'][0]['E'] - bg_m[0][0]
    hard1 = d_multi['on'][0]['N'][2] / d_multi['on'][0]['E'] - bg_m[2][0]
    soft2 = (d_multi['on'][1]['N'][0] / d_multi['on'][1]['E'] - bg_m[0][1]) / r_map
    hard2 = (d_multi['on'][1]['N'][2] / d_multi['on'][1]['E'] - bg_m[2][1]) / r_map
    ax.axhline(0, color='0.8', lw=0.7)
    ax.step(t1, hard1 - soft1, where='mid', color=TEAL, lw=0.9, label='Ep 1 (Hard − Soft)')
    ax.step(t2_aligned, hard2 - soft2, where='mid', color=ORANGE, lw=0.9, alpha=0.85,
            label='Ep 2 (Hard − Soft) / r')
    for bnd in (lo_t, hi_t):
        ax.axvline(bnd, color='0.4', ls='--', lw=0.9)
    txt = (f"Band fracs [{', '.join(d_multi['bands'])}]:  "
           f"Ep1=({frac[0,0]:.2f}, {frac[0,1]:.2f}, {frac[0,2]:.2f})  |  "
           f"Ep2=({frac[1,0]:.2f}, {frac[1,1]:.2f}, {frac[1,2]:.2f})")
    ax.text(0.01, 0.06, txt, transform=ax.transAxes, fontsize=7.8,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.8', alpha=0.85))
    ax.set_ylabel('Hard − Soft / det')
    ax.set_xlabel('Aligned time relative to Episode 1 clock (s)')
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def read_gbm_trigger_tte(bn: str, dets: list[str], search_dirs: list[Path] | None = None):
    """Read Fermi/GBM TTE + CTIME calibrated 5-channel events (channels 2-6) for a list of NaI dets."""
    if search_dirs is None:
        search_dirs = [GBM_DIR, SSD_MULTI / bn, SSD_MULTI]
    events = []
    trig_ref = None
    for det in dets:
        tte_p, ctime_p = None, None
        for root in search_dirs:
            if not root.is_dir():
                continue
            if tte_p is None:
                ms = sorted(root.rglob(f'glg_tte_{det}_{bn}_*.fit'))
                if ms:
                    tte_p = ms[-1]
            if ctime_p is None:
                ms = sorted(root.rglob(f'glg_ctime_{det}_{bn}_*.pha'))
                if ms:
                    ctime_p = ms[-1]
        if tte_p is None or ctime_p is None:
            raise FileNotFoundError(f'Missing TTE or CTIME for {bn} {det} in {search_dirs}')
        limits = fits.getdata(ctime_p, 'EBOUNDS')['E_MIN'][1:7].astype(float)
        with fits.open(tte_p, memmap=False) as hdu:
            trig = float(hdu[0].header['TRIGTIME'])
            if trig_ref is None:
                trig_ref = trig
            else:
                assert abs(trig - trig_ref) < 1e-3, f'TRIGTIME mismatch for {bn} {det}'
            t = hdu['EVENTS'].data['TIME'].astype(float) - trig
            pha = hdu['EVENTS'].data['PHA'].astype(int)
            eb = hdu['EBOUNDS'].data
            gti = np.c_[hdu['GTI'].data['START'].astype(float) - trig,
                        hdu['GTI'].data['STOP'].astype(float) - trig]
        assert np.array_equal(eb['CHANNEL'], np.arange(128))
        channel = np.searchsorted(limits, 0.5 * (eb['E_MIN'] + eb['E_MAX'])[pha], side='right') + 1
        events.append((t, pha, channel, gti))
    return trig_ref, events


def bin_gbm_events(events, edges: np.ndarray, groups=GBM_GROUPS):
    """Return (E[nbin], N[len(groups), nbin]) with exact GTI overlap and GBM dead-time correction."""
    nb = len(edges) - 1
    E = np.zeros(nb, dtype=float)
    N = np.zeros((len(groups), nb), dtype=float)
    a, b = edges[:-1], edges[1:]
    for t, pha, channel, gti in events:
        ov = np.zeros(nb, dtype=float)
        for s, e in gti:
            ov += np.maximum(0.0, np.minimum(b, e) - np.maximum(a, s))
        keep = (t >= edges[0]) & (t < edges[-1])
        tk, phak, ck = t[keep], pha[keep], channel[keep]
        dead = np.histogram(tk, edges, weights=np.where(phak == 127, 10.4e-6, 2.6e-6))[0]
        E += np.maximum(ov - dead, 0.0)
        for bi, grp in enumerate(groups):
            mask = np.isin(ck, grp)
            N[bi] += np.histogram(tk[mask], edges)[0]
    return E, N


def load_healpix_ring(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as h:
        hdr = h[1].header
        ordering = str(hdr.get('ORDERING', '')).strip().upper()
        p = np.maximum(np.asarray(h[1].data['PROBABILITY'], dtype=float).ravel(), 0.0)
        if ordering == 'NESTED':
            p = hp.reorder(p, n2r=True)
    return p / p.sum()
