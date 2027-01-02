"""Node-based Bayesian analysis for the triple-trigger repeating transient GRB 250702D/B/E.

Evaluates all three chronological trigger pairs:
  - D -> B (bn250702548 -> bn250702581, trigger separation  2823.732 s)
  - B -> E (bn250702581 -> bn250702682, trigger separation  8727.306 s)
  - D -> E (bn250702548 -> bn250702682, trigger separation 11551.038 s)

Uses exact Fermi/GBM TTE photon arrivals (detectors n7, n8, n9, na, nb; CTIME-calibrated
channels [(2,3), (4,), (5,)] = 12-50, 50-102, 102-294 keV) for all on-source bins,
combined with tight, locally bracketed CTIME integer-count background intervals right
around each trigger (avoiding the orbital curvature bias present over +/-1000 s baselines).
Official GBM HEALPix sky maps provide the sky overlap Bayes factor (both full and
mode-selected).

NOTE: As emphasized in `data/multi_peak_grbs/grb_multi_peak_posterior_odds.ipynb`,
these three pairwise results are diagnostic tests against H_U (independent bursts),
not three independent two-image systems or a three-image posterior.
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

DETS = ['n7', 'n8', 'n9', 'na', 'nb']
TRIGGERS = {
    'D': dict(bn='bn250702548', bg_ivs=[(-260.0, -110.0), (40.0, 380.0)]),
    'B': dict(bn='bn250702581', bg_ivs=[(-250.0, -60.0), (390.0, 520.0)]),
    'E': dict(bn='bn250702682', bg_ivs=[(-170.0, -30.0), (220.0, 420.0)]),
}

# Pair definitions: (earlier, later, start1_s, start2_s, width_ms, dt_ms, max_shift_steps)
# All on-source padded windows stay strictly inside TTE [-132, +477] s.
PAIR_CONFIGS = [
    ('D', 'B', -102.0, -52.0, 393216, 2048, 12),  # support=192, pad=12 (+/-24.6 s), covers all of D and B
    ('B', 'E', -52.0, -54.0, 393216, 2048, 16),   # support=192, pad=16 (+/-32.8 s), centered so boundary=False
    ('D', 'E', -102.0, -30.0, 262144, 2048, 12),  # support=128, pad=12 (+/-24.6 s), covers all of D and E
]


def load_ctime_off_source(bn: str, trig_ref: float, bg_ivs: list[tuple[float, float]], bin_s: float = 8.0):
    """Extract exact integer CTIME counts and live exposure in off-source intervals."""
    t_parts, E_parts, N_parts = [], [], []
    for lo, hi in bg_ivs:
        edges = np.arange(lo, hi + 1e-6, bin_s)
        E = np.zeros(len(edges) - 1, dtype=float)
        N = np.zeros((3, len(edges) - 1), dtype=float)
        for det in DETS:
            p = sorted((common.SSD_MULTI / bn).glob(f'glg_ctime_{det}_*.pha'))[0]
            with fits.open(p, memmap=False) as h:
                sp = h['SPECTRUM'].data
                tm = 0.5 * (sp['TIME'] + sp['ENDTIME']) - trig_ref
                exp = sp['EXPOSURE'].astype(float)
                cts = sp['COUNTS'].astype(float)
                c3 = np.vstack([cts[:, 1] + cts[:, 2], cts[:, 3], cts[:, 4]])
                idx = np.searchsorted(edges, tm) - 1
                ok = (idx >= 0) & (idx < len(edges) - 1) & (exp > 0)
                np.add.at(E, idx[ok], exp[ok])
                for b in range(3):
                    np.add.at(N[b], idx[ok], c3[b, ok])
        good = E > 0.5 * len(DETS) * bin_s
        t_parts.append(0.5 * (edges[1:] + edges[:-1])[good])
        E_parts.append(E[good])
        N_parts.append(N[:, good])
    return dict(
        t=np.concatenate(t_parts),
        E=np.concatenate(E_parts),
        N=np.hstack(N_parts),
    )


def main():
    # Load TTE events, CTIME backgrounds, and HEALPix maps for D, B, E
    data_cache = {}
    maps = {}
    for lab, cfg in TRIGGERS.items():
        bn = cfg['bn']
        trig, evs = common.read_gbm_trigger_tte(bn, DETS)
        off = load_ctime_off_source(bn, trig, cfg['bg_ivs'], bin_s=8.0)
        data_cache[lab] = dict(bn=bn, trig=trig, evs=evs, off=off)
        maps[lab] = common.load_healpix_ring(common.SSD_MULTI / bn / f'glg_healpix_all_{bn}.fit')

    all_fits, all_odds = [], []
    meta = {}

    for a, b, start1, start2, width_ms, dt_ms, max_sh in PAIR_CONFIGS:
        name = f'GRB250702{a}_{b}'
        trig_diff = data_cache[b]['trig'] - data_cache[a]['trig']
        delay0 = trig_diff + (start2 - start1)
        dt = dt_ms / 1000.0
        grid = common.physical_grid_ext(width_ms, dt, dt, max_shift_steps=max_sh)
        pad, support = grid['pad'], grid['support']

        on_list = []
        for lab, st in ((a, start1), (b, start2)):
            edges = st + dt * np.arange(-pad, support + pad + 1)
            E, N = common.bin_gbm_events(data_cache[lab]['evs'], edges)
            assert np.all(E > 0.5 * len(DETS) * dt), f'Low exposure bin in {name} {lab}'
            on_list.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E, N=N))

        d_multi = dict(
            event=name,
            dt=dt,
            window=support * dt,
            grid=grid,
            delay0=delay0,
            bands=list(common.GBM_BAND_NAMES),
            on=on_list,
            off=[data_cache[a]['off'], data_cache[b]['off']],
        )

        # Sky BF (both full and mode-selected)
        p1, p2 = maps[a], maps[b]
        sky_full = float(len(p1) * (p1 @ p2))
        sky_sel, _ = common.six_sky.overlap(np.array([p1, p2]))

        print(f'\n=== Running {name} (trig_diff={trig_diff:.3f}s, delay0={delay0:.3f}s, width={support*dt:.1f}s, dt={dt:.3f}s) ===', flush=True)
        fit_df, odds_df, zj, zm = common.evaluate_candidate(
            name, d_multi, sky_bf=float(sky_sel), H=49, R=41, x_max=72.0,
            r_min=0.05, r_max=5.0, bg_order=1, draws=4096, n_col=1000,
            compute_pop=True, fixed_delay_pop=True,
        )
        fit_df['B_sky_full'] = sky_full
        fit_df['trig_diff_s'] = trig_diff
        odds_df['B_sky_full'] = sky_full
        odds_df['OLU_full_sky'] = odds_df['OLU_time_sky_light'] * (sky_full / float(sky_sel))

        print(fit_df[['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']].to_string(index=False), flush=True)
        print(odds_df[['event', 'method', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']].to_string(index=False), flush=True)

        common.plot_aligned_fit(
            f'GRB 250702{a} vs GRB 250702{b} (Fermi/GBM n7,n8,n9,na,nb; 12–294 keV)',
            d_multi, zj, fit_df, PLOTS / f'{name}.png',
            ep_labels=(f'GRB 250702{a}', f'GRB 250702{b} (shifted & scaled)'),
        )

        fit_df.to_csv(OUT / f'{name}_fit.csv', index=False)
        odds_df.to_csv(OUT / f'{name}_odds.csv', index=False)
        all_fits.append(fit_df)
        all_odds.append(odds_df)
        meta[name] = dict(
            earlier=f'GRB250702{a}', later=f'GRB250702{b}',
            bn1=data_cache[a]['bn'], bn2=data_cache[b]['bn'],
            trig_diff_s=trig_diff, delay0_s=delay0,
            start1_s=start1, start2_s=start2,
            width_s=support * dt, dt_s=dt,
            sky_bf_full=sky_full, sky_bf_selected=float(sky_sel),
        )

    pd.concat(all_fits, ignore_index=True).to_csv(OUT / 'GRB250702BDE_fits.csv', index=False)
    pd.concat(all_odds, ignore_index=True).to_csv(OUT / 'GRB250702BDE_odds.csv', index=False)
    (OUT / 'GRB250702BDE_meta.json').write_text(json.dumps(meta, indent=2))
    print('\nSaved GRB 250702D/B/E results to', OUT)


if __name__ == '__main__':
    main()
