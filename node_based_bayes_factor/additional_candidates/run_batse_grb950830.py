"""Node-based Bayesian millilensing analysis for GRB 950830 (CGRO/BATSE trigger 3770).

Uses exact photon arrival times from the BATSE TTE photon list (`tte_list_3770.fits.gz`)
for the three triggered/bright LAD detectors (5, 6, 7; matching `tte_bfits_3770.fits.gz`
`CAL_DET = [5, 6, 7]`) combined with bracketed pre- and post-burst background intervals
from `tte_bfits_3770.fits.gz` ([-20, -0.5] s and [+1.5, +20] s) plus the post-burst
TTE tail ([+0.65, +1.40] s).

IMPORTANT INSTRUMENT NORMALIZATION:
  Each CGRO/BATSE LAD has ~2025 cm^2 geometric area vs ~126 cm^2 for a Fermi/GBM NaI
  detector (ratio = 16.07). Because the node Markov prior has a fixed stationary scale
  sigma_x = 24 (in sqrt(counts/s/NaI-det)) tuned to Fermi/GBM NaI rates, feeding raw
  per-LAD rates (~9,200 cts/s/LAD -> x ~ 96) directly into sigma_x = 24 imposes a large
  Gaussian tail penalty twice under H_U vs once under H_L (an artificial ~+18 log-unit
  boost to H_L). Expressing exposure in NaI-equivalent detector-seconds (area_scale =
  2025/126 = 16.07) places GRB 950830's peak rate at ~570 cts/s/NaI-eq (x ~ 23.9),
  squarely inside the GBM prior regime, while preserving exact integer photon counts and
  Poisson likelihoods.

Evaluates:
  1. Primary 3-band analysis (NaI-equivalent area scaling = 16.07, X_MAX=72, Ch1-3 = 25-320 keV).
  2. Full 4-channel cross-check (Ch1, Ch2, Ch3+4 = >25 keV, area_scale=16.07).
  3. 2 ms binning check (Ch1-3, area_scale=16.07).
  4. Area-scaling diagnostic (scale=10.0 and native unscaled LAD scale=1.0, showing the prior-scale effect).
  5. Five Poisson true-copy injections at the observed brightness/exposure to verify recoverability.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

import common

OUT = common.HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
PLOTS = OUT / 'light_curves'
PLOTS.mkdir(parents=True, exist_ok=True)

DETS_LAD = [5, 6, 7]  # Confirmed by tte_bfits_3770.fits.gz CAL_DET=[5,6,7]
LAD_TO_NAI_AREA = 2025.0 / 126.0  # 16.0714 (2025 cm^2 BATSE LAD / 126 cm^2 Fermi NaI)
BAND_NAMES_3CH = ['25-60 keV (Ch1)', '60-110 keV (Ch2)', '110-320 keV (Ch3)']
BAND_NAMES_ALL = ['25-60 keV (Ch1)', '60-110 keV (Ch2)', '>110 keV (Ch3+4)']


def load_batse_3770_photons():
    base = common.SSD_MULTI / '3770'
    with fits.open(base / 'tte_list_3770.fits.gz', memmap=False) as h:
        pl = h[2].data
        ts_list, ch_list = [], []
        t_min, t_max = -np.inf, np.inf
        for det in DETS_LAD:
            ts = pl['TIMES'][det].astype(float)
            ch = pl['CHANNELS'][det].astype(int)
            ts_list.append(ts)
            ch_list.append(ch)
            t_min = max(t_min, float(ts.min()))
            t_max = min(t_max, float(ts.max()))
    ts = np.concatenate(ts_list)
    ch = np.concatenate(ch_list)

    with fits.open(base / 'tte_bfits_3770.fits.gz', memmap=False) as h:
        d = h[2].data
        bt = d['TIMES'].astype(float)
        br = d['RATES'].astype(float)  # summed over 3 LADs
    return dict(ts=ts, ch=ch, t_min=t_min, t_max=t_max, bfits_t=bt, bfits_r=br, n_det=len(DETS_LAD))


def build_batse_dataset(raw_batse: dict, include_ch4: bool = False,
                        dt_ms: int = 4, ep1_start: float = -0.080,
                        width_ms: int = 224, delay0: float = 0.400,
                        area_scale: float = LAD_TO_NAI_AREA) -> dict:
    """Build 3-band dataset for GRB 950830 on an exact physical spline grid.

    With ep1_start=-0.080 s, dt_ms=4, pad=12 bins (48 ms), Episode 1 padded span is
    [-0.128, +0.192] s, strictly inside full TTE coverage [-0.1322, +1.4340] s (zero
    partial-exposure edge bins).
    """
    dt = dt_ms / 1000.0
    grid = common.physical_grid_ext(width_ms, dt, dt, max_shift_steps=12)
    pad = grid['pad']
    support = grid['support']

    def group_channels(ch_counts_4):
        if include_ch4:
            return np.vstack([ch_counts_4[0], ch_counts_4[1], ch_counts_4[2] + ch_counts_4[3]])
        return ch_counts_4[:3]

    ts, ch = raw_batse['ts'], raw_batse['ch']
    n_det = raw_batse['n_det']
    on_list = []
    for ep in range(2):
        t0 = ep1_start + ep * delay0
        edges = t0 + dt * np.arange(-pad, support + pad + 1)
        assert edges[0] >= raw_batse['t_min'], f'Ep {ep+1} starts before TTE: {edges[0]} < {raw_batse["t_min"]}'
        assert edges[-1] <= raw_batse['t_max'], f'Ep {ep+1} ends after TTE: {edges[-1]} > {raw_batse["t_max"]}'
        E = np.full(len(edges) - 1, n_det * area_scale * dt, dtype=float)
        c4 = np.array([np.histogram(ts[ch == c], edges)[0] for c in (1, 2, 3, 4)], dtype=float)
        on_list.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E, N=group_channels(c4)))

    # Bracketed off-source background: BFITS [-20, -0.5] and [1.5, 20] + TTE [0.65, 1.40]
    bt, br = raw_batse['bfits_t'], raw_batse['bfits_r']
    bdt = bt[:, 1] - bt[:, 0]
    m_bf = ((bt[:, 0] >= -20.0) & (bt[:, 1] <= -0.5)) | ((bt[:, 0] >= 1.5) & (bt[:, 1] <= 20.0))
    t_bf = 0.5 * (bt[m_bf, 0] + bt[m_bf, 1])
    E_bf = n_det * area_scale * bdt[m_bf]
    N_bf4 = np.round(br[m_bf].T * bdt[m_bf][None, :])

    e_tte_bg = np.arange(0.65, 1.40 + 1e-9, 0.064)
    t_tte_bg = 0.5 * (e_tte_bg[1:] + e_tte_bg[:-1])
    E_tte_bg = n_det * area_scale * np.diff(e_tte_bg)
    N_tte_bg4 = np.array([np.histogram(ts[ch == c], e_tte_bg)[0] for c in (1, 2, 3, 4)], dtype=float)

    t_off = np.concatenate([t_bf, t_tte_bg])
    order = np.argsort(t_off)
    off = dict(
        t=t_off[order],
        E=np.concatenate([E_bf, E_tte_bg])[order],
        N=group_channels(np.hstack([N_bf4, N_tte_bg4]))[:, order],
    )
    return dict(
        event='GRB950830', dt=dt, window=support * dt, grid=grid, delay0=delay0,
        bands=list(BAND_NAMES_ALL if include_ch4 else BAND_NAMES_3CH),
        on=on_list, off=[off, off],
    )


def main():
    raw_batse = load_batse_3770_photons()

    # 1. Primary fit: Ch1-3 (25-320 keV), exact NaI-equivalent collecting area (16.07x), X_MAX=72
    d_prim = build_batse_dataset(raw_batse, include_ch4=False, dt_ms=4, ep1_start=-0.080,
                                 width_ms=224, delay0=0.400, area_scale=LAD_TO_NAI_AREA)
    fit_prim, odds_prim, zj_prim, zm_prim = common.evaluate_candidate(
        'GRB950830', d_prim, sky_bf=None, H=49, R=41, x_max=72.0,
        r_min=0.1, r_max=2.0, bg_order=1, draws=4096, n_col=1000, compute_pop=True,
    )
    print('=== GRB 950830 Primary (BATSE Ch1-3, 25-320 keV, NaI-eq area 16.07x, X_MAX=72) ===')
    print(fit_prim[['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC', 'ess_col_LC']].to_string(index=False))

    common.plot_aligned_fit(
        'GRB 950830 (BATSE 3770; LADs 5,6,7; 25–320 keV; NaI-eq rate scale)',
        d_prim, zj_prim, fit_prim, PLOTS / 'GRB950830.png',
        ep_labels=('Pulse 1', 'Pulse 2 (shifted & scaled)'),
    )

    checks = []
    for _, r in fit_prim.iterrows():
        checks.append(dict(variant='primary_ch123_4ms_NaIeq16x', **r.to_dict()))

    # 2. All 4 channels (Ch1, Ch2, Ch3+4, >25 keV) at NaI-eq area
    d_4ch = build_batse_dataset(raw_batse, include_ch4=True, dt_ms=4, ep1_start=-0.080,
                                width_ms=224, delay0=0.400, area_scale=LAD_TO_NAI_AREA)
    fit_4ch, _, zj_4ch, _ = common.evaluate_candidate(
        'GRB950830_all4ch', d_4ch, sky_bf=None, H=49, R=41, x_max=72.0,
        r_min=0.1, r_max=2.0, bg_order=1, draws=4096, n_col=1000, compute_pop=False,
    )
    print('\n=== GRB 950830 All 4 Channels (Ch1, Ch2, Ch3+4, NaI-eq 16.07x) ===')
    print(fit_4ch[['event', 'method', 'delay_s', 'ratio', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC']].to_string(index=False))
    for _, r in fit_4ch.iterrows():
        checks.append(dict(variant='all4ch_4ms_NaIeq16x', **r.to_dict()))

    # 3. 2 ms binning check at NaI-eq area
    d_2ms = build_batse_dataset(raw_batse, include_ch4=False, dt_ms=2, ep1_start=-0.080,
                                width_ms=224, delay0=0.400, area_scale=LAD_TO_NAI_AREA)
    fit_2ms, _, _, _ = common.evaluate_candidate(
        'GRB950830_2ms', d_2ms, sky_bf=None, H=49, R=41, x_max=72.0,
        r_min=0.1, r_max=2.0, bg_order=1, draws=2048, n_col=500, compute_pop=False,
    )
    print('\n=== GRB 950830 2 ms Binning Check (NaI-eq 16.07x) ===')
    print(fit_2ms[['event', 'method', 'delay_s', 'ratio', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC']].to_string(index=False))
    for _, r in fit_2ms.iterrows():
        checks.append(dict(variant='ch123_2ms_NaIeq16x', **r.to_dict()))

    # 4. Area-scaling diagnostic: scale=10.0 and unscaled LAD scale=1.0
    for tag, sc, xm in [('ch123_4ms_scale10x', 10.0, 72.0), ('ch123_4ms_unscaled_LAD1x_prior_artifact', 1.0, 140.0)]:
        d_s = build_batse_dataset(raw_batse, include_ch4=False, dt_ms=4, ep1_start=-0.080,
                                  width_ms=224, delay0=0.400, area_scale=sc)
        f_s, _, _, _ = common.evaluate_candidate(
            f'GRB950830_{tag}', d_s, sky_bf=None, H=49, R=41, x_max=xm,
            r_min=0.1, r_max=2.0, bg_order=1, draws=2048, n_col=500, compute_pop=False,
        )
        print(f'\n=== GRB 950830 {tag} ===')
        print(f_s[['event', 'method', 'delay_s', 'ratio', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC']].to_string(index=False))
        for _, r in f_s.iterrows():
            checks.append(dict(variant=tag, **r.to_dict()))

    # 5. Five synthetic true-copy Poisson injections at NaI-eq scale=16.07
    c1, c2, _ = common.modal_shared_curve(zj_prim)
    ds_prim = common.to_summed(d_prim)
    bg_prim = zj_prim['bg'][0]
    inj_rows = []
    for seed in [101, 102, 103, 104, 105]:
        rng = np.random.default_rng(seed)
        dsim = dict(ds_prim)
        dsim['on'] = [
            dict(t=ds_prim['on'][0]['t'], E=ds_prim['on'][0]['E'],
                 N=rng.poisson((c1 + bg_prim[0]) * ds_prim['on'][0]['E'])[None, :].astype(float)),
            dict(t=ds_prim['on'][1]['t'], E=ds_prim['on'][1]['E'],
                 N=rng.poisson((c2 + bg_prim[1]) * ds_prim['on'][1]['E'])[None, :].astype(float)),
        ]
        zsim = common.fit_morphology(dsim, H=49, R=41, x_max=72.0)
        inj_rows.append(dict(seed=seed, lnB_morph_fixed=zsim['lnB'], delay_s=zsim['dt_map'], ratio=zsim['r_map']))
    inj_df = pd.DataFrame(inj_rows)
    print('\n=== GRB 950830 True-Copy Poisson Injections (NaI-eq 16.07x) ===')
    print(inj_df.to_string(index=False))

    fit_prim.to_csv(OUT / 'GRB950830_fit.csv', index=False)
    odds_prim.to_csv(OUT / 'GRB950830_odds.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'GRB950830_sensitivity.csv', index=False)
    inj_df.to_csv(OUT / 'GRB950830_copy_injections.csv', index=False)
    common.plot_aligned_fit(
        'GRB 950830 (BATSE 3770; LADs 5,6,7; Ch1, Ch2, Ch3+4; NaI-eq rate scale)',
        d_4ch, zj_4ch, fit_4ch, PLOTS / 'GRB950830_all4ch.png',
        ep_labels=('Pulse 1', 'Pulse 2 (shifted & scaled)'),
    )
    print('\nSaved updated GRB950830 results to', OUT)


if __name__ == '__main__':
    main()
