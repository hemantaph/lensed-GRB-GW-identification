"""Compile unified summary CSV and README combining six_candidates + additional_candidates."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
SIX_RES = HERE.parent / 'six_candidates' / 'results'


def load_six_summary() -> pd.DataFrame:
    jo = pd.read_csv(SIX_RES / 'joint_odds_verified.csv')
    jc = pd.read_csv(SIX_RES / 'joint_comparison.csv').set_index('event')
    mc = pd.read_csv(SIX_RES / 'multiband_comparison.csv').set_index('event')
    rows = []
    for r in jo.itertuples():
        ev = r.event
        rows.append(dict(
            event=ev,
            group='six_candidates (Zhao+2025)',
            instrument='Fermi/GBM',
            trigger_type='single-trigger',
            delay_s=float(r._2),  # 'time delay (s)'
            ratio=float(jc.loc[ev, 'ratio']) if 'ratio' in jc.columns else np.nan,
            B_sky=float(r._4),    # 'BLU sky'
            B_time=float(r._3),   # 'BLU time'
            lnB_morph=float(jc.loc[ev, 'lnB_morph_LC']) if 'lnB_morph_LC' in jc.columns else np.nan,
            lnB_col=float(jc.loc[ev, 'lnB_colour_LC']) if 'lnB_colour_LC' in jc.columns else np.nan,
            lnB_LC_joint=float(np.log(r._5)) if r._5 > 0 else np.nan,
            lnB_LC_3band=float(mc.loc[ev, 'lnB_LC']) if 'lnB_LC' in mc.columns else np.nan,
            OLU_joint=float(r._6),  # 'OLU time-sky-light'
            P_lens_joint=float(r.P_lens),
        ))
    return pd.DataFrame(rows)


def load_additional_summary() -> pd.DataFrame:
    specs = [
        ('GRB950830', 'additional_BATSE (Paynter+2021)', 'CGRO/BATSE (LADs 5,6,7)', 'single-trigger'),
        ('GRB201104A_ab', 'additional_GBM (Wang+2022)', 'Fermi/GBM (n3,n4,n6,n7,n8)', 'single-trigger'),
        ('GRB201104A_bc', 'additional_GBM (Wang+2022)', 'Fermi/GBM (n3,n4,n6,n7,n8)', 'single-trigger'),
        ('GRB201104A_ac', 'additional_GBM (Wang+2022)', 'Fermi/GBM (n3,n4,n6,n7,n8)', 'single-trigger'),
        ('GRB220627A', 'additional_GBM (Huang+2022 / Levan+2025)', 'Fermi/GBM (2 triggers)', 'double-trigger'),
        ('GRB250702D_B', 'additional_GBM (GCN 40931)', 'Fermi/GBM (3 triggers)', 'repeated-trigger'),
        ('GRB250702B_E', 'additional_GBM (GCN 40931)', 'Fermi/GBM (3 triggers)', 'repeated-trigger'),
        ('GRB250702D_E', 'additional_GBM (GCN 40931)', 'Fermi/GBM (3 triggers)', 'repeated-trigger'),
    ]
    rows = []
    for ev, grp, inst, ttype in specs:
        f = pd.read_csv(RES / f'{ev}_fit.csv').set_index('method')
        o = pd.read_csv(RES / f'{ev}_odds.csv').set_index('method')
        jf, mf = f.loc['joint'], f.loc['multiband']
        jo = o.loc['joint']
        rows.append(dict(
            event=ev,
            group=grp,
            instrument=inst,
            trigger_type=ttype,
            delay_s=float(jf['delay_s']),
            ratio=float(jf['ratio']),
            B_sky=float(jf['B_sky']) if pd.notna(jf['B_sky']) else np.nan,
            B_time=float(jf['B_time']) if pd.notna(jf['B_time']) else np.nan,
            lnB_morph=float(jf['lnB_morph_LC']),
            lnB_col=float(jf['lnB_colour_LC']),
            lnB_LC_joint=float(jf['lnB_LC']),
            lnB_LC_3band=float(mf['lnB_LC']),
            OLU_joint=float(jo['OLU_time_sky_light']) if pd.notna(jo['OLU_time_sky_light']) else np.nan,
            P_lens_joint=float(jo['P_lens']) if pd.notna(jo['P_lens']) else np.nan,
        ))
    return pd.DataFrame(rows)


def fmt_val(v, fmt='{:.2f}'):
    if pd.isna(v):
        return '—'
    return fmt.format(v)


def fmt_sci(v):
    if pd.isna(v):
        return '—'
    if v == 0:
        return '<1e-300'
    if 1e-3 <= abs(v) < 1e4:
        return f'{v:.4g}'
    return f'{v:.2e}'


def main():
    df_add = load_additional_summary()
    df_add.to_csv(RES / 'additional_candidates_summary.csv', index=False)

    # Read six_candidates cleanly directly from per-event fit/odds CSVs
    six_rows = []
    for ev in ['GRB210812A', 'GRB081126A', 'GRB081122A', 'GRB200716C', 'GRB110517B', 'GRB090717A']:
        f = pd.read_csv(SIX_RES / f'{ev}_fit.csv').set_index('method')
        o = pd.read_csv(SIX_RES / f'{ev}_odds.csv', index_col=0)
        jf, mf = f.loc['joint'], f.loc['multiband']
        jo = o.loc['joint']
        six_rows.append(dict(
            event=ev,
            group='six_candidates (Zhao+2025)',
            instrument='Fermi/GBM',
            trigger_type='single-trigger',
            delay_s=float(jf['delay']),
            ratio=float(jf['ratio']),
            B_sky=float(jo['BLU time-sky'] / jf['B_time']),
            B_time=float(jf['B_time']),
            lnB_morph=float(jf['lnB_morph_LC']),
            lnB_col=float(jf['lnB_colour_LC']),
            lnB_LC_joint=float(jf['lnB_LC']),
            lnB_LC_3band=float(mf['lnB_LC']),
            OLU_joint=float(jo['OLU time-sky-light']),
            P_lens_joint=float(jo['P_lens']),
        ))
    df_six = pd.DataFrame(six_rows)
    df_all = pd.concat([df_six, df_add], ignore_index=True)
    df_all.to_csv(RES / 'all_candidates_summary.csv', index=False)

    # Write README.md
    lines = [
        '# Additional Millilensing & Multi-Episode GRB Candidates',
        '',
        'Companion to `../six_candidates/` using the identical physical node-spline model (`common.py`,',
        'sharing `short_grb_node_analysis/short_grb_lib.py` and `six_candidates/{fitting,odds,sky}.py`).',
        '',
        '## Included Systems',
        '',
        '1. **GRB 950830 (`CGRO/BATSE` trigger `3770`)** — Paynter et al. (2021); Mukherjee & Nemiroff (2024a).',
        '   Single-trigger subsecond (~0.40 s) millilensing candidate analyzed from BATSE TTE photon arrivals',
        '   (LADs 5, 6, 7) + bracketed BFITS background using the automatic `select_window` (`[-0.080, +0.208] s`,',
        '   width `288 ms`), normalized to exact *Fermi*/GBM NaI-equivalent collecting area (`2025 / 126 = 16.07x`)',
        '   so rates sit in the calibrated GBM prior regime (`sigma_x = 24`). Verified with 20 paired copy vs real',
        '   short-GRB donor FAR controls (`GRB950830_false_alarms.csv`, `0/20` false alarms in both integrated',
        '   and multiband fits under NaI-eq, vs `10–25%` false-positive rate above 0 under unscaled LAD `1x`).',
        '2. **GRB 201104A (`Fermi/GBM` `bn201104001`)** — Wang et al. (2022, `arXiv:2205.02982`).',
        '   Single-trigger "repetitive" burst with three episodes (`a`, `b`, `c`; official BCAT NaI detectors',
        '   `n3, n4, n6, n7, n8`) and episode-level GDT-Fermi DoL sky maps.',
        '3. **GRB 220627A (`Fermi/GBM` `bn220627890` & `bn220627901`)** — Huang et al. (2022, `arXiv:2208.14333`);',
        '   de Wet et al. (2023); Levan et al. (2025, `arXiv:2503.19977` Table 1). Double-trigger ~956 s',
        '   lensing candidate (classified as ultra-long GRB via *Fermi*-LAT), analyzed with official BCAT NaI',
        '   TTE data and GBM HEALPix sky maps (`B_sky = 65.45`).',
        '4. **GRB 250702D / 250702B / 250702E (`Fermi/GBM` `bn250702548 / 581 / 682`)** — GCN 40931;',
        '   Neights et al. (2025). Repeating transient across three triggers (~2.8–11.5 ks); all three',
        '   chronological pairs (`D→B`, `B→E`, `D→E`) analyzed with TTE on-source counts, tight locally',
        '   bracketed CTIME backgrounds, and official GBM HEALPix sky maps.',
        '',
        '## Summary Results (Additional Candidates)',
        '',
        '| Event | Type | $\\Delta t$ (s) | $r$ | $\\mathcal B_\\Omega$ | $\\ln \\mathcal B_{\\rm morph}$ | $\\ln \\mathcal B_{\\rm col}$ | $\\ln \\mathcal B_{\\rm LC,joint}$ | $\\ln \\mathcal B_{\\rm LC,3band}$ | $\\mathcal O^{\\rm L}_{\\rm U,joint}$ (ref) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in df_add.itertuples():
        lines.append(
            f'| `{r.event}` | {r.trigger_type} | {fmt_val(r.delay_s, "{:.3f}")} | {fmt_val(r.ratio, "{:.3f}")} | '
            f'{fmt_val(r.B_sky, "{:.2f}")} | {fmt_val(r.lnB_morph, "{:+.2f}")} | {fmt_val(r.lnB_col, "{:+.2f}")} | '
            f'{fmt_val(r.lnB_LC_joint, "{:+.2f}")} | {fmt_val(r.lnB_LC_3band, "{:+.2f}")} | {fmt_sci(r.OLU_joint)} |'
        )

    lines += [
        '',
        '> **Caveats:** Reference $\\mathcal O^{\\rm L}_{\\rm U}$ uses the 1-year LeR galaxy-scale short-GRB',
        '> population model against independent bursts ($H_U$), matching `../six_candidates/` and',
        '> `data/multi_peak_grbs/grb_multi_peak_posterior_odds.ipynb`. For single-trigger episodes and',
        '> repeated triggers from one transient, the physical alternative is intrinsic recurrence ($H_R$);',
        '> light-curve Bayes factors ($\\ln\\mathcal B_{\\rm morph}, \\ln\\mathcal B_{\\rm col}, \\ln\\mathcal B_{\\rm LC}$)',
        '> are the primary diagnostic. BATSE 3770 has no comparable HEALPix sky map.',
        '',
        '## Aligned Light Curves & Controls',
        '',
        '![GRB950830](results/light_curves/GRB950830.png)',
        '![GRB950830_controls](results/light_curves/GRB950830_controls.png)',
        '![GRB201104A_ab](results/light_curves/GRB201104A_ab.png)',
        '![GRB201104A_bc](results/light_curves/GRB201104A_bc.png)',
        '![GRB201104A_ac](results/light_curves/GRB201104A_ac.png)',
        '![GRB220627A](results/light_curves/GRB220627A.png)',
        '![GRB250702D_B](results/light_curves/GRB250702D_B.png)',
        '![GRB250702B_E](results/light_curves/GRB250702B_E.png)',
        '![GRB250702D_E](results/light_curves/GRB250702D_E.png)',
    ]
    (HERE / 'README.md').write_text('\n'.join(lines) + '\n')
    print(df_all[['event', 'trigger_type', 'delay_s', 'ratio', 'B_sky', 'lnB_morph', 'lnB_col', 'lnB_LC_joint', 'lnB_LC_3band', 'OLU_joint']].to_string(index=False))
    print('\nWrote README.md and all_candidates_summary.csv')


if __name__ == '__main__':
    main()
