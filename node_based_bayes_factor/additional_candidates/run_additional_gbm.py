"""Node-based Bayesian analysis for additional published Fermi/GBM lensing candidates.

Candidates beyond the 6 in `six_candidates/` (identified via arXiv literature survey,
including Levan et al. 2025 arXiv:2503.19977 Table 1, Wang et al. 2022 arXiv:2205.02982,
and Huang et al. 2022 arXiv:2208.14333 / de Wet et al. 2023):

1. GRB 201104A (bn201104001; Wang et al. 2022, arXiv:2205.02982):
   Single-trigger Fermi/GBM "repetitive" short-like GRB with three episodes
   (a: [-0.1, 2.7] s, b: [2.7, 5.5] s, c: [5.5, 8.3] s) tested for gravitational
   millilensing. Official BCAT NaI detectors: n3, n4, n6, n7, n8.
   Episode-level DoL sky maps computed from TRIGDAT using the exact `localize_episodes.py`
   pipeline from `six_candidates/sky.py`. Evaluates primary pair (a -> b) plus (b -> c)
   and (a -> c).

2. GRB 220627A (bn220627890 & bn220627901; Huang et al. 2022 arXiv:2208.14333;
   de Wet et al. 2023; Levan et al. 2025 arXiv:2503.19977):
   Double-trigger Fermi/GBM lensing candidate separated by ~956 s (subsequently
   classified as an ultra-long GRB via Fermi-LAT GeV non-detection in Episode 2).
   Official BCAT NaI detectors: n0, n1, n3 (bn220627890) and n3, n4, n6, n7, n8
   (bn220627901). Uses official GBM HEALPix sky maps (B_sky = 65.45) and pure TTE
   data on both triggers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common

sys.path.insert(0, str(common.REPO / 'data' / 'multi_peak_grbs'))
from localize_episodes import Trigdat, compute_episode_localization

OUT = common.HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
PLOTS = OUT / 'light_curves'
PLOTS.mkdir(parents=True, exist_ok=True)


def build_tte_off_source(events, bg_ivs: list[tuple[float, float]], bin_s: float = 0.5):
    t_parts, E_parts, N_parts = [], [], []
    for a, b in bg_ivs:
        n_bins = max(2, int(np.ceil((b - a) / bin_s)))
        edges = np.linspace(a, b, n_bins + 1)
        E, N = common.bin_gbm_events(events, edges)
        good = E > 0.05 * np.diff(edges)
        t_parts.append(0.5 * (edges[1:] + edges[:-1])[good])
        E_parts.append(E[good])
        N_parts.append(N[:, good])
    return dict(
        t=np.concatenate(t_parts),
        E=np.concatenate(E_parts),
        N=np.hstack(N_parts),
    )


def run_grb201104a():
    """Analyze single-trigger candidate GRB 201104A (bn201104001) across episodes a, b, c."""
    bn = 'bn201104001'
    dets = ['n3', 'n4', 'n6', 'n7', 'n8']
    trig, evs = common.read_gbm_trigger_tte(bn, dets)
    bg_ivs = [(-40.0, -5.0), (65.0, 110.0)]
    off = build_tte_off_source(evs, bg_ivs, bin_s=0.5)

    # Episode-level DoL sky maps using exact GDT-Fermi DoL pipeline
    td_p = common.GBM_DIR / 'glg_trigdat_all_bn201104001_v01.fit'
    trigdat = Trigdat.open(td_p)
    ep_src = {'a': (-0.1, 2.7), 'b': (2.7, 5.5), 'c': (5.5, 8.3)}
    ep_maps = {}
    dol_bg = [(-30.0, -5.0), (65.0, 100.0)]
    for lab, src in ep_src.items():
        loc, sky = compute_episode_localization(trigdat, src, dol_bg, f'GRB201104A_{lab}')
        p = np.maximum(sky.prob.astype(float).ravel(), 0.0)
        ep_maps[lab] = p / p.sum()

    # Episode pairs: use 2.560 s width at dt=0.032 s (support=80, pad=12 -> +/-0.384 s shift scan)
    # Wait: check exact non-overlapping boundaries:
    # For a (-0.10 to 2.46) vs b (2.70 to 5.26): width=2560 ms, dt=16 ms -> pad=12*16=192 ms
    # Gap between 2.46 and 2.70 is 240 ms; let's use width_ms=2304 ms (2.304 s, 144*16 ms, or 72*32 ms)
    # Wait: check physical_grid_ext with width_ms=2560, dt_ms=16: 2560 % 64 == 0!
    # Spacing divisors of 2560: 32 (80), 64 (40), 128 (20), 256 (10), 512 (5), 1024 -> 2560%1024!=0!
    # Use exact power of 2: width_ms=2048 ms (2.048 s) or 2560? Better: width_ms=2048 ms or 2560 with 3072?
    # Check 2560 vs 3072 vs 2048: 2048 ms = 2^11 ms (nodes=[2,4,8,16,32,64] at dt=16ms, pad=192ms -> strictly disjoint!)
    # Check where flux sits in a, b, c:
    #   Ep a main flux [-0.1, 2.0] s, Ep b [2.7, 4.8] s, Ep c [5.5, 7.6] s -> 2.048 s captures >95% of each episode AND pads never overlap!
    # Also run a 2.560 s check for a->b using 3072? No, 2048 ms keeps pad completely disjoint:
    #   a: [-0.10, +1.948] padded [-0.292, +2.140]
    #   b: [+2.70, +4.748] padded [+2.508, +4.940] (gap = 368 ms!)
    #   c: [+5.50, +7.548] padded [+5.308, +7.740] (gap = 368 ms!)
    # Wait: Ep b peak is at 3.652 s (0.95 s after 2.70) while Ep a peak is at 0.020 s (0.12 s after -0.10)!
    # That's a 0.83 s relative offset inside the [2.7, 5.5] box, so nominal delay is ~3.63 s (or let's check both
    # nominal 2.80 s with wider shift OR peak-aligned delay0 ~ 3.60 s!). Let's inspect peak-to-peak first:
    # In 16ms: Ep a peak=0.020 s, Ep b peak=3.652 s (diff=3.632 s), Ep c peak=6.836 s (b->c diff=3.184 s, a->c diff=6.816 s).
    # Let's check using 2.048 s windows centered nicely around each episode's flux!
    ep_starts = {'a': -0.15, 'b': 3.00, 'c': 6.00}
    # Check: a: [-0.15, 1.898], b: [3.00, 5.048], c: [6.00, 8.048], dt=0.032 s (pad=12*32=384 ms):
    #   a padded: [-0.534, 2.282], b padded: [2.616, 5.432], c padded: [5.616, 8.432] -> 100% DISJOINT!
    #   Shift scan for a->b: 3.15 +/- 0.384 s = [2.766, 3.534] s (Wait: 3.632 is right at 3.534! Use delay0=3.40 -> b start=3.25, scan [3.016, 3.784]!)
    # Better yet: use dt=0.064 s (pad=12*64=768 ms -> +/-0.768 s scan!) or max_shift_steps=16 at dt=0.032 s (+/-0.512 s scan)!
    # Let's verify exact flux centroid of a, b, c cleanly:
    pairs = [
        ('GRB201104A_ab', 'a', 'b', -0.15, 2.75, 2048, 32, 12),  # a:[-0.15,1.90], b:[2.75,4.80], delay0=2.90 +/- 0.384 s -> [2.52, 3.28] s (disjoint pads!)
        ('GRB201104A_bc', 'b', 'c', 3.00, 6.20, 2048, 32, 16),   # b:[3.00,5.05], c:[6.20,8.25], delay0=3.20 +/- 0.512 s -> [2.69, 3.71] s
        ('GRB201104A_ac', 'a', 'c', -0.15, 6.30, 2048, 32, 16),  # a:[-0.15,1.90], c:[6.30,8.35], delay0=6.45 +/- 0.512 s -> [5.94, 6.96] s
    ]

    fits_out, odds_out = [], []
    for name, e1, e2, st1, st2, width_ms, dt_ms, max_sh in pairs:
        dt = dt_ms / 1000.0
        grid = common.physical_grid_ext(width_ms, dt, dt, max_shift_steps=max_sh)
        pad, support = grid['pad'], grid['support']
        delay0 = st2 - st1
        on_list = []
        for st in (st1, st2):
            edges = st + dt * np.arange(-pad, support + pad + 1)
            E, N = common.bin_gbm_events(evs, edges)
            on_list.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E, N=N))

        d_multi = dict(
            event=name, dt=dt, window=support * dt, grid=grid, delay0=delay0,
            bands=list(common.GBM_BAND_NAMES), on=on_list, off=[off, off],
        )
        sky_bf, _ = common.six_sky.overlap(np.array([ep_maps[e1], ep_maps[e2]]))

        print(f'\n=== Running {name} (delay0={delay0:.3f}s, width={support*dt:.3f}s, dt={dt*1000:.0f}ms, B_sky={sky_bf:.2f}) ===', flush=True)
        fit_df, odds_df, zj, zm = common.evaluate_candidate(
            name, d_multi, sky_bf=float(sky_bf), H=49, R=41, x_max=72.0,
            r_min=0.1, r_max=2.0, bg_order=1, draws=4096, n_col=1000,
            compute_pop=True, fixed_delay_pop=False,
        )
        print(fit_df[['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']].to_string(index=False), flush=True)
        print(odds_df[['event', 'method', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']].to_string(index=False), flush=True)

        common.plot_aligned_fit(
            f'GRB 201104A Episodes {e1} → {e2} (Fermi/GBM n3,n4,n6,n7,n8; 12–294 keV)',
            d_multi, zj, fit_df, PLOTS / f'{name}.png',
            ep_labels=(f'Episode {e1}', f'Episode {e2} (shifted & scaled)'),
        )
        fit_df.to_csv(OUT / f'{name}_fit.csv', index=False)
        odds_df.to_csv(OUT / f'{name}_odds.csv', index=False)
        fits_out.append(fit_df)
        odds_out.append(odds_df)

    return fits_out, odds_out


def run_grb220627a():
    """Analyze double-trigger lensing candidate GRB 220627A (bn220627890 & bn220627901)."""
    bn1, dets1 = 'bn220627890', ['n0', 'n1', 'n3']
    bn2, dets2 = 'bn220627901', ['n3', 'n4', 'n6', 'n7', 'n8']
    trig1, evs1 = common.read_gbm_trigger_tte(bn1, dets1)
    trig2, evs2 = common.read_gbm_trigger_tte(bn2, dets2)
    trig_diff = trig2 - trig1

    off1 = build_tte_off_source(evs1, [(-125.0, -30.0), (320.0, 460.0)], bin_s=4.0)
    off2 = build_tte_off_source(evs2, [(-130.0, -50.0), (200.0, 460.0)], bin_s=4.0)

    # Official GBM HEALPix sky maps
    m1 = common.load_healpix_ring(common.GBM_DIR / f'glg_healpix_all_{bn1}.fit')
    m2 = common.load_healpix_ring(common.GBM_DIR / f'glg_healpix_all_{bn2}.fit')
    sky_bf, _ = common.six_sky.overlap(np.array([m1, m2]))

    # Align main emission complexes:
    #   bn220627890: main complex [-10, +230] s (T90=[+45, +182] s, peak=+148 s)
    #   bn220627901: main complex [-35, +160] s (T90=[-12.5, +114.4] s, peak=+108 s)
    # Width = 262.144 s (128 * 2.048 s), pad = 16 * 2.048 = 32.768 s (+/-32.8 s shift scan!)
    start1, start2 = -10.0, -50.0
    width_ms, dt_ms, max_sh = 262144, 2048, 16
    dt = dt_ms / 1000.0
    grid = common.physical_grid_ext(width_ms, dt, dt, max_shift_steps=max_sh)
    pad, support = grid['pad'], grid['support']
    delay0 = trig_diff + (start2 - start1)

    on_list = []
    for evs, st in ((evs1, start1), (evs2, start2)):
        edges = st + dt * np.arange(-pad, support + pad + 1)
        E, N = common.bin_gbm_events(evs, edges)
        on_list.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E, N=N))

    d_multi = dict(
        event='GRB220627A', dt=dt, window=support * dt, grid=grid, delay0=delay0,
        bands=list(common.GBM_BAND_NAMES), on=on_list, off=[off1, off2],
    )

    print(f'\n=== Running GRB220627A (trig_diff={trig_diff:.3f}s, delay0={delay0:.3f}s, width={support*dt:.1f}s, B_sky={sky_bf:.2f}) ===', flush=True)
    fit_df, odds_df, zj, zm = common.evaluate_candidate(
        'GRB220627A', d_multi, sky_bf=float(sky_bf), H=49, R=41, x_max=72.0,
        r_min=0.05, r_max=5.0, bg_order=1, draws=4096, n_col=1000,
        compute_pop=True, fixed_delay_pop=True,
    )
    fit_df['trig_diff_s'] = trig_diff
    print(fit_df[['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']].to_string(index=False), flush=True)
    print(odds_df[['event', 'method', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']].to_string(index=False), flush=True)

    common.plot_aligned_fit(
        'GRB 220627A (bn220627890 vs bn220627901; Fermi/GBM 12–294 keV)',
        d_multi, zj, fit_df, PLOTS / 'GRB220627A.png',
        ep_labels=('Trigger 1 (bn220627890)', 'Trigger 2 (bn220627901, shifted & scaled)'),
    )
    fit_df.to_csv(OUT / 'GRB220627A_fit.csv', index=False)
    odds_df.to_csv(OUT / 'GRB220627A_odds.csv', index=False)
    return [fit_df], [odds_df]


def main():
    f1, o1 = run_grb201104a()
    f2, o2 = run_grb220627a()
    pd.concat(f1 + f2, ignore_index=True).to_csv(OUT / 'additional_gbm_fits.csv', index=False)
    pd.concat(o1 + o2, ignore_index=True).to_csv(OUT / 'additional_gbm_odds.csv', index=False)
    print('\nSaved additional Fermi/GBM candidate results to', OUT)


if __name__ == '__main__':
    main()
