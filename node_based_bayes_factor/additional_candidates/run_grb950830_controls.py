"""Paired copy and real short-GRB donor false-alarm rate (FAR) checks for GRB 950830.

Mirrors `node_based_bayes_factor/six_candidates/fitting.py` (`independent_fit`,
`trials`, `pilot_fit`, `false_alarms`, `plot_checks`) and `run_controls.py`.

Runs BOTH:
  1. NaI-equivalent collecting area scaling (`area_scale = 2025/126 = 16.0714`, X_MAX=72, H=25, dx=3.00)
     — the same prior scale as Fermi/GBM `six_candidates/`.
  2. Native unscaled BATSE LAD (`area_scale = 1.0`, X_MAX=140, H=49, dx=2.92)
     — empirically testing whether feeding raw LAD rates (~9200 cts/s/LAD, peak x ~ 96)
       into the GBM prior (sigma_x = 24) inflates the false-alarm rate for unrelated donors.

For each scaling, evaluates on 20 real short-GRB donors (`0.08 <= T90 <= 0.45 s` from
`single_trigger_template_bank`, brightest 20 passing template retention >= 0.70, no cherry-picking):
  - Suite A (natural 3-band donors): donors keep their intrinsic 3-band shapes & band ratios
    (normalized to GRB 950830 Pulse 2 total net counts), mirroring `six_candidates`.
  - Suite B (band-matched donors, NaI-eq): each donor band is normalized to GRB 950830 Pulse 2's
    per-band net counts to eliminate any GBM (10-300 keV) vs BATSE (25-320 keV) bandpass mismatch,
    isolating pure morphology + intra-band shape false alarms.

Every trial (observed, copies, donors) runs independent automatic window selection
(`independent_interval` + `common_window`, clipped to TTE coverage and disjoint episodes)
AND evaluates both the integrated (`joint`: morphology + 3-band colour) and `multiband` (3-band)
node fits with background marginalization. Also cross-checks the highest-scoring donor on the
full production grid (`H=49, R=41, draws=4096, n_col=1000`).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

import common
import run_batse_grb950830 as bat

OUT = common.HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
PLOTS = OUT / 'light_curves'
PLOTS.mkdir(parents=True, exist_ok=True)

# Wide 2 ms context for GRB 950830:
# Ep 1 spans [-0.128, +0.256] s (384 ms); Ep 2 spans [+0.272, +0.656] s (384 ms).
# Both lie strictly inside tte_list [-0.1322, +1.4340] s and are strictly disjoint (0.256 < 0.272).
WIDE_LEFT_MS = -128
WIDE_RIGHT_MS = 256
WIDE_WIDTH_MS = WIDE_RIGHT_MS - WIDE_LEFT_MS  # 384 ms (192 bins at 2 ms, 96 bins at 4 ms)
DELAY0 = 0.400
N_DONORS = 20


def build_wide_batse(raw_batse: dict, area_scale: float) -> dict:
    """Build 2 ms wide count/exposure arrays for GRB 950830 Ep1 & Ep2 + bracketed off-source."""
    dt2 = 0.002
    n_bins = WIDE_WIDTH_MS // 2  # 192 bins
    ts, ch = raw_batse['ts'], raw_batse['ch']
    n_det = raw_batse['n_det']
    on2 = []
    for ep in range(2):
        t0 = WIDE_LEFT_MS / 1000.0 + ep * DELAY0
        edges = t0 + dt2 * np.arange(n_bins + 1)
        assert edges[0] >= raw_batse['t_min'] and edges[-1] <= raw_batse['t_max']
        E = np.full(n_bins, n_det * area_scale * dt2, dtype=float)
        N = np.array([np.histogram(ts[ch == c], edges)[0] for c in (1, 2, 3)], dtype=float)
        on2.append(dict(t=0.5 * (edges[1:] + edges[:-1]), E=E, N=N))

    d_ref = bat.build_batse_dataset(raw_batse, include_ch4=False, area_scale=area_scale)
    return dict(
        left_ms=WIDE_LEFT_MS, right_ms=WIDE_RIGHT_MS, width_ms=WIDE_WIDTH_MS,
        delay0=DELAY0, area_scale=area_scale,
        on=on2, off=d_ref['off'],
        bands=list(bat.BAND_NAMES_3CH),
    )


def rebin_wide(wide: dict, left_ms: int, right_ms: int, base_ms: int, search: bool = False) -> dict:
    """Exact rebinning of 2 ms wide arrays to (left_ms, right_ms, base_ms)."""
    dt = base_ms / 1000.0
    grid = common.physical_grid_ext(right_ms - left_ms, dt, dt, max_shift_steps=12)
    if search:
        grid['pad'] = 0
    pad_ms = grid['pad'] * base_ms
    first = (left_ms - pad_ms - wide['left_ms']) // 2
    last = (right_ms + pad_ms - wide['left_ms']) // 2
    assert 0 <= first < last <= (wide['width_ms'] // 2), (
        f'Rebin out of bounds: [{left_ms - pad_ms}, {right_ms + pad_ms}] vs [{wide["left_ms"]}, {wide["right_ms"]}]'
    )
    k = base_ms // 2
    on_list = []
    for ep in range(2):
        w = wide['on'][ep]
        t = w['t'][first:last].reshape(-1, k).mean(1)
        E = w['E'][first:last].reshape(-1, k).sum(1)
        N = w['N'][:, first:last].reshape(3, -1, k).sum(2)
        on_list.append(dict(t=t, E=E, N=N))
    return dict(
        event='GRB950830', dt=dt, window=grid['support'] * dt,
        grid=grid, delay0=wide['delay0'], bands=wide['bands'],
        bounds=(left_ms, right_ms, base_ms),
        on=on_list, off=wide['off'],
    )


def select_window_batse(wide: dict, x_max: float) -> tuple[dict, bool, list]:
    """Automatic independent_interval + common_window selection clipped to TTE wide bounds."""
    d_search = common.to_summed(rebin_wide(wide, WIDE_LEFT_MS, WIDE_RIGHT_MS, 4, search=True))
    bg = common.backgrounds(d_search)[0]
    old_xm = common.shared.X_MAX
    common.shared.X_MAX = x_max
    try:
        active = [
            common.shared.independent_interval(
                d_search['on'][k], bg[k], d_search['grid'], 0.0 + k * wide['delay0'], d_search['dt']
            )
            for k in range(2)
        ]
    finally:
        common.shared.X_MAX = old_xm
    left, right, base = common.shared.common_window(active)
    l_lim = wide['left_ms'] + 12 * base
    r_lim = wide['right_ms'] - 12 * base
    clipped = (left < l_lim) or (right > r_lim)
    if clipped:
        left = max(left, l_lim)
        right = min(right, r_lim)
        # Ensure width >= 16*base (at least 64 ms) and multiple of 4*base
        extra = (left - right) % (4 * base)
        if left - extra >= l_lim:
            left -= extra
        elif right + extra <= r_lim:
            right += extra
        else:
            right -= (right - left) % (4 * base)
    d_sel = rebin_wide(wide, left, right, base, search=False)
    return d_sel, clipped, active


def independent_fit_band(on_ep: dict, bg_ep: np.ndarray, b: int, grid: dict, x_max: float) -> np.ndarray:
    """Modal spline rate curve for one episode and one band (matching six_candidates/fitting.py)."""
    x = np.linspace(0.0, x_max, 49)
    h = x * x
    best = -np.inf
    best_curve = None
    for n in grid['nodes']:
        prior = common.markov_prior(n, x, common.SMOOTH * grid['scale'], grid)
        edges = common.segment_loglik(on_ep['N'][b], on_ep['E'], bg_ep, n, h, 1.0, 0, grid['support'], grid)
        sc = common.forward(edges, prior)
        if sc > best:
            best = sc
            best_curve = common.spline(common.modal_heights(edges, prior, h), 0, grid=grid)
    return best_curve


def fit_batse_templates(wide: dict, x_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit independent 3-band 2 ms modal templates for GRB 950830 Ep1 and Ep2 on the search region."""
    d_s = rebin_wide(wide, WIDE_LEFT_MS, WIDE_RIGHT_MS, 4, search=True)
    bg = common.backgrounds(d_s)
    tpls = []
    for ep in range(2):
        rates = [independent_fit_band(d_s['on'][ep], bg[b][ep], b, d_s['grid'], x_max) for b in range(3)]
        tpls.append(np.repeat(rates, 2, axis=1))  # 4 ms -> 2 ms (192 bins)
    return tpls[0], tpls[1]


def build_short_grb_donors(n_donors: int = N_DONORS, target_len_2ms: int = 192,
                           peak_idx_target: int = 60) -> list[dict]:
    """Build real 3-band 2 ms short-GRB donor templates from single_trigger_template_bank."""
    idx = pd.read_csv(common.shared.BANK_DIR / 'index.csv')
    tte_files = pd.read_csv(common.shared.BANK_DIR / 'tte_files.csv')
    sub = idx[(idx['t90_s'] >= 0.08) & (idx['t90_s'] <= 0.45)].copy()

    # Rank objectively by total burst SNR (no cherry-picking)
    ranked = []
    for r in sub.itertuples():
        f = np.load(common.shared.BANK_DIR / r.file)
        edges = f['edges_s']
        t = 0.5 * (edges[1:] + edges[:-1])
        m = (t >= r.t90_start_s - 0.05) & (t <= r.t90_start_s + r.t90_s + 0.05)
        cts = f['counts'][:, m].sum()
        live = f['live_s'][:, m].sum()
        bg_rate = (f['bg_counts'] / np.maximum(f['bg_live_s'], 1e-6)).mean()
        bg_exp = bg_rate * live
        net = cts - bg_exp
        snr = net / np.sqrt(max(bg_exp, 1.0))
        ranked.append((float(snr), str(r.trigger), float(r.t90_s), float(r.t90_start_s)))
    ranked.sort(reverse=True)

    idx_by_trig = idx.set_index('trigger')
    donors = []
    dt_fit = 0.004
    width_ms = 512  # 512 ms fit window centered around donor T90 peak -> 128 bins at 4 ms
    grid_d = common.physical_grid_ext(width_ms, dt_fit, dt_fit, max_shift_steps=12)
    grid_d['pad'] = 0

    for snr, bn, t90, t90_start in ranked:
        if len(donors) >= n_donors:
            break
        tr = common.shared.read_trigger_events(bn, idx_by_trig, tte_files)
        # Find 4 ms peak within T90 +/- 0.15 s
        p_edges = np.arange(t90_start - 0.15, t90_start + t90 + 0.15 + dt_fit, dt_fit)
        Ep, Np = common.shared.bin_trigger(tr, p_edges)
        rt = Np.sum(0) / np.maximum(Ep, 1e-6 * dt_fit)
        rt_sm = np.convolve(rt, np.ones(3) / 3.0, mode='same') if len(rt) >= 3 else rt
        pk_t = float(0.5 * (p_edges[1:] + p_edges[:-1])[int(np.argmax(rt_sm))])

        # Bin donor over [pk_t - 0.256, pk_t + 0.256] at 4 ms
        edges = (pk_t - 0.256) + dt_fit * np.arange(width_ms // 4 + 1)
        E_on, N_on = common.shared.bin_trigger(tr, edges)
        if np.any(E_on <= 0.1 * dt_fit):
            continue
        on_ep = dict(t=0.5 * (edges[1:] + edges[:-1]), E=E_on, N=N_on)

        # Off-source background
        excl_lo, excl_hi = edges[0] - 0.5, edges[-1] + 0.5
        t_p, E_p, N_p = [], [], []
        ivs = tr['bg_intervals']
        if ivs.ndim == 1:
            ivs = ivs.reshape(-1, 2)
        for lo, hi in ivs:
            lo, hi = max(float(lo), -24.0), min(float(hi), 60.0)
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
                Eo, No = common.shared.bin_trigger(tr, e)
                good = Eo > 0.05 * np.diff(e)
                if good.any():
                    t_p.append(0.5 * (e[1:] + e[:-1])[good])
                    E_p.append(Eo[good])
                    N_p.append(No[:, good])
        if not t_p:
            continue
        off_ep = dict(t=np.concatenate(t_p), E=np.concatenate(E_p), N=np.hstack(N_p))
        bg_ep = [common.fit_background(off_ep, on_ep['t'], b, order=1)[0] for b in range(3)]

        # Fit 3-band independent spline template (x_max=120 to cover bright short GRBs)
        rates = [independent_fit_band(on_ep, bg_ep[b], b, grid_d, x_max=120.0) for b in range(3)]
        tpl2 = np.repeat(rates, 2, axis=1)  # (3, 256) at 2 ms
        if tpl2.sum() <= 0 or np.any(tpl2.sum(1) <= 0):
            continue

        # Check retention when peak-aligned into GRB 950830 Pulse 2's 384 ms wide region
        pk_d = int(tpl2.sum(0).argmax())
        pos = peak_idx_target - pk_d
        a, b_end = max(0, pos), min(target_len_2ms, pos + tpl2.shape[1])
        retained = float(tpl2[:, a - pos:b_end - pos].sum() / tpl2.sum())
        if retained < 0.70:
            continue

        donors.append(dict(
            trigger=bn, t90_s=t90, snr=snr, retained_wide=retained,
            band_fracs=(tpl2.sum(1) / tpl2.sum()).tolist(),
            template=tpl2,
        ))

    assert len(donors) == n_donors, f'Only found {len(donors)} donors (wanted {n_donors})'
    return donors


def evaluate_pilot_trial(d_multi: dict, x_max: float, H: int, R: int,
                         draws: int, n_col: int, seed: int) -> dict:
    """Run both joint (morph + colour) and multiband pilot fits with background marginalization."""
    d_sum = common.to_summed(d_multi, '+'.join(d_multi['bands']))
    zj = common.fit_morphology(d_sum, H=H, R=R, x_max=x_max, r_min=0.1, r_max=2.0, bg_order=1)
    bg_j = common.average_background(zj, zj['wL'], zj['wU'], draws=draws, seed=seed)
    col = common.colour_factor(zj, d_multi, zj['wL'], zj['wU'], seed=seed + 1, n_col=n_col)
    lnB_morph = float(zj['lnB'] + bg_j['delta'])
    lnB_col = float(col['L']['joint'][common.SIGMA_L] - col['U']['joint'][common.SIGMA_U])

    zm = common.fit_multiband(d_multi, H=H, R=R, x_max=x_max, r_min=0.1, r_max=2.0, bg_order=1)
    bg_m = common.average_background(zm, zm['wL'], zm['wU'], draws=draws, seed=seed + 2)
    lnB_multi = float(zm['lnB'] + bg_m['delta'])

    return dict(
        morph=lnB_morph,
        colour=lnB_col,
        joint=lnB_morph + lnB_col,
        multiband=lnB_multi,
        morph_fixed=float(zj['lnB']),
        multi_fixed=float(zm['lnB']),
        delay=float(zj['dt_map']),
        ratio=float(zj['r_map']),
        multi_delay=float(zm['dt_map']),
        multi_ratio=float(zm['r_map']),
        boundary_joint=bool(abs(zj['shift_map']) == max(abs(zj['shifts']))),
        boundary_multi=bool(abs(zm['shift_map']) == max(abs(zm['shifts']))),
        ess_bg=float(min(bg_j['ess'].values())),
        ess_col=float(min(v['ess'] for v in col.values())),
        ess_multi=float(min(bg_m['ess'].values())),
    )


def make_trials(wide: dict, tpl1: np.ndarray, tpl2: np.ndarray, donors: list[dict],
                match_band_counts: bool = False, seed_base: int = 51000):
    """Yield (kind, donor_name, seed, retained, sim_wide) for observed + paired copies/donors."""
    yield 'data', 'observed', 967, 1.0, wide

    length = tpl1.shape[1]  # 192 bins at 2 ms
    E1 = wide['on'][0]['E']
    E2 = wide['on'][1]['E']
    target_total = float((tpl2 @ E2).sum())
    target_bands = tpl2 @ E2  # shape (3,)
    pk2 = int(tpl2.sum(0).argmax())

    # Full 2 ms background rates on wide['on']
    bg_full = []
    for ep in range(2):
        bg_full.append([common.fit_background(wide['off'][ep], wide['on'][ep]['t'], b, order=1)[0]
                        for b in range(3)])

    for i, don in enumerate(donors):
        seed = seed_base + i
        for kind in ('copy', 'donor'):
            rng = np.random.default_rng(seed)
            if kind == 'copy':
                pulse = tpl1
                pos = 0
            else:
                pulse = don['template']
                pos = pk2 - int(pulse.sum(0).argmax())

            shifted = np.zeros_like(tpl1)
            a, b_end = max(0, pos), min(length, pos + pulse.shape[1])
            shifted[:, a:b_end] = pulse[:, a - pos:b_end - pos]
            retained = float(shifted.sum() / pulse.sum())

            if kind == 'donor' and match_band_counts:
                # Normalize each band independently to Pulse 2's expected net counts
                for b_idx in range(3):
                    cur = float(shifted[b_idx] @ E2)
                    if cur > 0:
                        shifted[b_idx] *= target_bands[b_idx] / cur
            else:
                # Match total expected net counts to Pulse 2 (exact six_candidates rule)
                shifted *= target_total / float((shifted @ E2).sum())

            sim = dict(wide)
            sim_on = []
            for ep, curve in enumerate((tpl1, shifted)):
                on = wide['on'][ep]
                N_sim = np.empty_like(on['N'])
                for b_idx in range(3):
                    lam = np.maximum((bg_full[ep][b_idx] + curve[b_idx]) * on['E'], 1e-9)
                    N_sim[b_idx] = rng.poisson(lam).astype(float)
                sim_on.append(dict(t=on['t'], E=on['E'], N=N_sim))
            sim['on'] = sim_on
            yield kind, don['trigger'], seed, retained, sim


def run_one_trial(suite: str, kind: str, donor_name: str, seed: int, retained: float,
                  sim_wide: dict, x_max: float, H: int, R: int, draws: int, n_col: int,
                  fixed_bounds: tuple[int, int, int] | None = None) -> dict:
    if fixed_bounds is not None:
        d_sel = rebin_wide(sim_wide, *fixed_bounds, search=False)
        clipped = False
    else:
        d_sel, clipped, _ = select_window_batse(sim_wide, x_max=x_max)
    left, right, base = d_sel['bounds']
    res = evaluate_pilot_trial(d_sel, x_max=x_max, H=H, R=R, draws=draws, n_col=n_col, seed=seed + 1000)
    return dict(
        suite=suite, kind=kind, donor=donor_name, seed=seed, retained=retained,
        start_s=left / 1000.0, window_s=(right - left) / 1000.0, dt_ms=base,
        limited=clipped, **res,
    )


def summarize_suite(df: pd.DataFrame, suite_label: str) -> pd.DataFrame:
    obs = df[df['kind'] == 'data'].iloc[0]
    copies = df[df['kind'] == 'copy'].set_index('seed').sort_index()
    donors = df[df['kind'] == 'donor'].set_index('seed').sort_index()
    assert len(copies) == len(donors) == N_DONORS
    assert copies['donor'].equals(donors['donor'])
    rows = []
    for method in ['morph', 'joint', 'multiband']:
        x, y = copies[method], donors[method]
        rows.append(dict(
            suite=suite_label,
            method=method,
            observed=float(obs[method]),
            copy_median=float(x.median()),
            copy_min=float(x.min()),
            copy_max=float(x.max()),
            donor_median=float(y.median()),
            donor_max=float(y.max()),
            copy_wins=int((x > y).sum()),
            positive_donors=int((y > 0).sum()),
            positive_copies=int((x > 0).sum()),
            false_alarms_ge_obs=int((y >= obs[method]).sum()),
            trials=len(y),
            far_ge_obs=float((y >= obs[method]).mean()),
            far_gt_0=float((y > 0).mean()),
        ))
    return pd.DataFrame(rows)


def plot_controls_comparison(df_nai: pd.DataFrame, df_nai_bm: pd.DataFrame,
                             df_lad: pd.DataFrame, out_path: Path):
    """Side-by-side paired copy vs donor control plot matching six_candidates/fitting.py."""
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.0), sharey=True, layout='constrained')
    suites = [
        (df_nai, 'NaI-eq 16.07× (X_MAX=72, H=25) — Natural 3-band donors'),
        (df_nai_bm, 'NaI-eq 16.07× (X_MAX=72, H=25) — Colour-matched donors'),
        (df_lad, 'Unscaled LAD 1× (X_MAX=140, H=49) — Natural donors (prior mismatch)'),
    ]
    for row_i, (df, title) in enumerate(suites):
        donor = df[df['kind'] == 'donor'].sort_values('seed')
        copy = df[df['kind'] == 'copy'].sort_values('seed')
        obs = df[df['kind'] == 'data'].iloc[0]
        y = np.arange(len(donor))
        for col_i, method in enumerate(['joint', 'multiband']):
            ax = axes[row_i, col_i]
            ax.axvline(0.0, color='0.75', ls=':', lw=0.9)
            ax.axvline(obs[method], color=common.NAVY, ls='--', lw=1.3,
                       label=f'Observed ({obs[method]:+.1f})')
            ax.hlines(y, donor[method], copy[method], color='#ccd4df', lw=1.0)
            ax.scatter(donor[method], y, color=common.ORANGE, s=22, zorder=3, label='Real short-GRB donor')
            ax.scatter(copy[method], y, color=common.TEAL, s=22, zorder=3, label='True copy')
            ax.set_yticks(y, donor['donor'].str.replace('bn', 'GRB'))
            ax.set_xscale('symlog', linthresh=10)
            ax.spines[['top', 'right']].set_visible(False)
            n_fa = int((donor[method] >= obs[method]).sum())
            n_pos = int((donor[method] > 0).sum())
            ax.set_title(f'{title}\n{method.capitalize()} | FAR(>=obs)={n_fa}/{len(donor)}, donors>0={n_pos}/{len(donor)}',
                         fontsize=8.5)
            ax.legend(frameon=False, fontsize=7.5, loc='lower left')
            if row_i == 2:
                ax.set_xlabel('ln BLU (light curve)')
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    raw_batse = bat.load_batse_3770_photons()

    # Build wide 2 ms datasets for both normalizations
    wide_nai = build_wide_batse(raw_batse, area_scale=bat.LAD_TO_NAI_AREA)
    wide_lad = build_wide_batse(raw_batse, area_scale=1.0)

    print('Fitting independent 3-band GRB 950830 templates...', flush=True)
    tpl1_nai, tpl2_nai = fit_batse_templates(wide_nai, x_max=72.0)
    tpl1_lad, tpl2_lad = fit_batse_templates(wide_lad, x_max=140.0)
    pk2_idx = int(tpl2_nai.sum(0).argmax())
    print(f'GRB 950830 Pulse 2 template peak bin={pk2_idx} (t={(WIDE_LEFT_MS + 2*pk2_idx)/1000.0 + DELAY0:.3f} s)', flush=True)

    print(f'Building {N_DONORS} real short-GRB donor templates from single_trigger_template_bank...', flush=True)
    donors = build_short_grb_donors(n_donors=N_DONORS, target_len_2ms=WIDE_WIDTH_MS // 2, peak_idx_target=pk2_idx)
    donor_meta = pd.DataFrame([
        dict(trigger=d['trigger'], t90_s=d['t90_s'], snr=d['snr'],
             retained_wide=d['retained_wide'],
             f0=d['band_fracs'][0], f1=d['band_fracs'][1], f2=d['band_fracs'][2])
        for d in donors
    ])
    print(donor_meta.to_string(index=False), flush=True)
    donor_meta.to_csv(OUT / 'GRB950830_donors.csv', index=False)

    # Suite 1: NaI-eq 16.07x, automatic window selection, natural 3-band donors
    print('\n=== Suite 1: NaI-eq 16.07x (X_MAX=72, H=25, R=21, auto window, natural 3-band donors) ===', flush=True)
    trials_nai = list(make_trials(wide_nai, tpl1_nai, tpl2_nai, donors, match_band_counts=False, seed_base=51000))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows_nai = Parallel(n_jobs=5)(
            delayed(run_one_trial)('NaIeq16x_auto_natural', *tr, 72.0, 25, 21, 512, 128, None)
            for tr in trials_nai
        )
    df_nai = pd.DataFrame(rows_nai)
    df_nai.to_csv(OUT / 'GRB950830_pilot_NaIeq_auto_natural.csv', index=False)
    sum_nai = summarize_suite(df_nai, 'NaIeq16x_auto_natural')
    print(sum_nai.to_string(index=False), flush=True)

    # Suite 2: NaI-eq 16.07x, automatic window selection, band-matched (colour-matched) donors
    print('\n=== Suite 2: NaI-eq 16.07x (X_MAX=72, H=25, R=21, auto window, colour-matched donors) ===', flush=True)
    trials_nai_bm = list(make_trials(wide_nai, tpl1_nai, tpl2_nai, donors, match_band_counts=True, seed_base=52000))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows_nai_bm = Parallel(n_jobs=5)(
            delayed(run_one_trial)('NaIeq16x_auto_bandmatched', *tr, 72.0, 25, 21, 512, 128, None)
            for tr in trials_nai_bm
        )
    df_nai_bm = pd.DataFrame(rows_nai_bm)
    df_nai_bm.to_csv(OUT / 'GRB950830_pilot_NaIeq_auto_bandmatched.csv', index=False)
    sum_nai_bm = summarize_suite(df_nai_bm, 'NaIeq16x_auto_bandmatched')
    print(sum_nai_bm.to_string(index=False), flush=True)

    # Suite 3: NaI-eq 16.07x, fixed 224 ms window [-80, +144] (matching run_batse_grb950830.py)
    print('\n=== Suite 3: NaI-eq 16.07x (X_MAX=72, H=25, R=21, fixed 224ms window, natural donors) ===', flush=True)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows_nai_fix = Parallel(n_jobs=5)(
            delayed(run_one_trial)('NaIeq16x_fixed224ms_natural', *tr, 72.0, 25, 21, 512, 128, (-80, 144, 4))
            for tr in trials_nai
        )
    df_nai_fix = pd.DataFrame(rows_nai_fix)
    df_nai_fix.to_csv(OUT / 'GRB950830_pilot_NaIeq_fixed224ms.csv', index=False)
    sum_nai_fix = summarize_suite(df_nai_fix, 'NaIeq16x_fixed224ms_natural')
    print(sum_nai_fix.to_string(index=False), flush=True)

    # Suite 4: Unscaled LAD 1x (X_MAX=140, H=49, R=21, auto window, natural 3-band donors)
    print('\n=== Suite 4: Unscaled LAD 1x (X_MAX=140, H=49, R=21, auto window, natural 3-band donors) ===', flush=True)
    trials_lad = list(make_trials(wide_lad, tpl1_lad, tpl2_lad, donors, match_band_counts=False, seed_base=53000))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows_lad = Parallel(n_jobs=5)(
            delayed(run_one_trial)('LAD1x_auto_natural', *tr, 140.0, 49, 21, 512, 128, None)
            for tr in trials_lad
        )
    df_lad = pd.DataFrame(rows_lad)
    df_lad.to_csv(OUT / 'GRB950830_pilot_LAD1x_auto_natural.csv', index=False)
    sum_lad = summarize_suite(df_lad, 'LAD1x_auto_natural')
    print(sum_lad.to_string(index=False), flush=True)

    # Full-grid cross-check on Observed (auto window) + highest-scoring donor in Suite 1 & Suite 2
    print('\n=== Full-grid (H=49, R=41, draws=4096, n_col=1000) cross-check ===', flush=True)
    full_rows = []
    # Observed on auto-selected window (NaI-eq)
    obs_res = run_one_trial('NaIeq16x_auto_full', 'data', 'observed', 967, 1.0, wide_nai, 72.0, 49, 41, 4096, 1000, None)
    full_rows.append(obs_res)
    # Highest-scoring donor in Suite 1 (joint) & (multiband)
    d1_only = df_nai[df_nai['kind'] == 'donor']
    for tag, col_name, tlist, df_src in [
        ('top_donor_natural_joint', 'joint', trials_nai, d1_only),
        ('top_donor_natural_multi', 'multiband', trials_nai, d1_only),
        ('top_donor_bandmatched_joint', 'joint', trials_nai_bm, df_nai_bm[df_nai_bm['kind'] == 'donor']),
        ('top_donor_bandmatched_multi', 'multiband', trials_nai_bm, df_nai_bm[df_nai_bm['kind'] == 'donor']),
    ]:
        best_row = df_src.loc[df_src[col_name].idxmax()]
        match = [tr for tr in tlist if tr[0] == 'donor' and tr[1] == best_row['donor']][0]
        fr = run_one_trial(tag, *match, 72.0, 49, 41, 4096, 1000, None)
        full_rows.append(fr)
    full_df = pd.DataFrame(full_rows)
    print(full_df[['suite', 'kind', 'donor', 'start_s', 'window_s', 'morph', 'colour', 'joint', 'multiband', 'ess_bg', 'ess_multi']].to_string(index=False), flush=True)
    full_df.to_csv(OUT / 'GRB950830_fullgrid_crosscheck.csv', index=False)

    all_sum = pd.concat([sum_nai, sum_nai_bm, sum_nai_fix, sum_lad], ignore_index=True)
    all_sum.to_csv(OUT / 'GRB950830_false_alarms.csv', index=False)
    plot_controls_comparison(df_nai, df_nai_bm, df_lad, PLOTS / 'GRB950830_controls.png')
    print('\nSaved GRB 950830 FAR summary and control plots to', OUT)


if __name__ == '__main__':
    main()
