"""Build rich, self-contained Jupyter notebooks for each additional candidate,
matching the multi-section structure and embedded plots of `../six_candidates/*.ipynb`."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return dict(
        id=uuid.uuid4().hex[:8],
        cell_type='markdown',
        metadata={},
        source=[line + '\n' for line in text.strip('\n').split('\n')],
    )


def code(text: str) -> dict:
    return dict(
        id=uuid.uuid4().hex[:8],
        cell_type='code',
        execution_count=None,
        metadata={},
        outputs=[],
        source=[line + '\n' for line in text.strip('\n').split('\n')],
    )


def write_nb(path: Path, cells: list[dict]):
    nb = dict(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name='ler', language='python', name='ler'),
            language_info=dict(name='python', version='3.10'),
        ),
        nbformat=4,
        nbformat_minor=5,
    )
    path.write_text(json.dumps(nb, indent=1))


def main():
    # ------------------------------------------------------------------
    # 1. GRB 950830 (CGRO/BATSE 3770)
    # ------------------------------------------------------------------
    write_nb(HERE / 'GRB950830.ipynb', [
        md("""# GRB 950830 (CGRO/BATSE 3770) · two-episode analysis

Select the common source interval (`288 ms` in `4 ms` bins, `[-0.080, +0.208] s`) from independent
fits on BATSE TTE photon arrivals (`tte_list_3770.fits.gz`, LADs 5, 6, 7; 25–320 keV) with bracketed
BFITS background (`tte_bfits_3770.fits.gz`), scaled to *Fermi*/GBM NaI-equivalent collecting area
(`2025 / 126 = 16.07×`) so rates sit in the GBM-calibrated prior regime.

- **References:** Paynter et al. (2021, *Nat. Astron.* 5, 560); Mukherjee & Nemiroff (2024a, *MNRAS* 527, L132)."""),
        code("""from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image

RES = Path('results')
PLOTS = RES / 'light_curves'
print('Primary window: [-0.080, +0.208] s (288 ms), dt = 4 ms, BATSE LADs 5,6,7, NaI-eq area scale = 16.0714x')"""),
        md("""### Evidence and reference odds

The light-curve Bayes factor uses uniform reference priors in delay and log ratio. Because BATSE 3770
lacks an equivalent GBM HEALPix sky map, we report reference one-year LeR short-GRB posterior odds
from the sky-neutral lower bound ($\\mathcal B_\\Omega = 1$) through representative $\\sim 4^\\circ$
BATSE sky overlaps ($\\mathcal B_\\Omega \\approx 100\\text{--}200$)."""),
        code("""fit = pd.read_csv(RES / 'GRB950830_fit.csv')
olu = pd.read_csv(RES / 'GRB950830_olu_vs_bsky.csv')
print('Primary fit (joint and three-band):')
display(fit[['event', 'method', 'delay_s', 'ratio', 'boundary', 'B_time',
             'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'lnB_pop', 'ess_bg_LC', 'ess_col_LC']])
print('Reference OLU vs sky overlap factor B_sky:')
display(olu[['method', 'B_sky', 'lnB_LC', 'lnB_pop', 'OLU_ref', 'P_lens_ref', 'note']])"""),
        md("""### Observed light curves and conditional shared fit

Aligned Pulse 1 and shifted/scaled Pulse 2 with the modal shared spline, Pearson residuals,
and hard-minus-soft colour evolution (top: primary 25–320 keV Ch1–3; bottom: all 4 channels Ch1, Ch2, Ch3+4)."""),
        code("""display(Image(filename=str(PLOTS / 'GRB950830.png')))
display(Image(filename=str(PLOTS / 'GRB950830_all4ch.png')))"""),
        md("""### Paired copy and real short-GRB donor false-alarm rate (FAR) controls

Evaluated against 20 real *Fermi*/GBM short-GRB donors ($0.08 \\le T_{90} \\le 0.45\\,\\mathrm{s}$)
in both integrated (`joint`) and `multiband` (three-band) fits, comparing NaI-equivalent scaling
(natural and colour-matched donors) against unscaled per-LAD rates (`1×`, showing the prior-scale
mismatch artifact)."""),
        code("""display(pd.read_csv(RES / 'GRB950830_false_alarms.csv')[
    ['suite', 'method', 'observed', 'copy_median', 'donor_median', 'donor_max',
     'copy_wins', 'positive_donors', 'false_alarms_ge_obs', 'trials', 'far_ge_obs', 'far_gt_0']
])
display(pd.read_csv(RES / 'GRB950830_fullgrid_crosscheck.csv')[
    ['suite', 'kind', 'donor', 'start_s', 'window_s', 'morph', 'colour', 'joint', 'multiband', 'ess_bg', 'ess_multi']
])
display(Image(filename=str(PLOTS / 'GRB950830_controls.png')))"""),
        md("""### Sensitivity checks (window, channel selection, binning, area scale)"""),
        code("""display(pd.read_csv(RES / 'GRB950830_sensitivity.csv')[
    ['variant', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC']
])"""),
    ])

    # ------------------------------------------------------------------
    # 2. GRB 201104A (Fermi/GBM bn201104001)
    # ------------------------------------------------------------------
    write_nb(HERE / 'GRB201104A.ipynb', [
        md("""# GRB 201104A (`bn201104001`) · three-episode millilensing analysis

*Fermi*/GBM single-trigger "repetitive" short-like burst with three sequential episodes
(`a: [-0.1, 2.7] s`, `b: [2.7, 5.5] s`, `c: [5.5, 8.3] s`; official BCAT NaI detectors
`n3, n4, n6, n7, n8`, CTIME-calibrated 12–294 keV bands). Evaluates all three chronological
pairs (`a→b`, `b→c`, `a→c`) with episode-level GDT-Fermi DoL sky maps.

- **Reference:** Wang, Jiang & Ren (2022, *ApJ* 935, 179; `arXiv:2205.02982`)."""),
        code("""from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

import common
sys.path.insert(0, str(common.REPO / 'data' / 'multi_peak_grbs'))
from localize_episodes import Trigdat, compute_episode_localization

RES = Path('results')
PLOTS = RES / 'light_curves'

# Overview 32 ms broadband light curve showing episodes a, b, c
trig, evs = common.read_gbm_trigger_tte('bn201104001', ['n3', 'n4', 'n6', 'n7', 'n8'])
edges = np.arange(-1.0, 9.5, 0.032)
E, N = common.bin_gbm_events(evs, edges)
t = 0.5 * (edges[1:] + edges[:-1])
rate = N.sum(0) / E
bg = np.median(rate[(t < -0.2) | (t > 8.6)])

fig, ax = plt.subplots(figsize=(8.2, 2.6), layout='constrained')
ax.step(t, rate - bg, where='mid', color='#203956', lw=0.9)
for lab, (lo, hi), col in [('a', (-0.1, 2.7), '#087e78'), ('b', (2.7, 5.5), '#cc571d'), ('c', (5.5, 8.3), '#6b4c9a')]:
    ax.axvspan(lo, hi, color=col, alpha=0.10)
    ax.text(0.5 * (lo + hi), (rate - bg).max() * 0.90, f'Episode {lab}', ha='center', fontsize=9, weight='bold', color=col)
ax.axhline(0, color='0.6', lw=0.6)
ax.set(xlabel='Time since trigger (s)', ylabel='Net rate / det (cts/s)',
       title='GRB 201104A (bn201104001; 12–294 keV; 32 ms bins) — Episodes a, b, c')
ax.spines[['top', 'right']].set_visible(False)
plt.show()"""),
        md("""### Episode localisations

TRIGDAT DoL sky maps with HITL systematics and Earth masking for episodes `a`, `b`, and `c`,
showing the 50% (solid) and 90% (dashed) sky overlap contours for each pair."""),
        code("""td_p = common.GBM_DIR / 'glg_trigdat_all_bn201104001_v01.fit'
trigdat = Trigdat.open(td_p)
ep_src = {'a': (-0.1, 2.7), 'b': (2.7, 5.5), 'c': (5.5, 8.3)}
dol_bg = [(-30.0, -5.0), (65.0, 100.0)]
ep_maps = {}
for lab, src in ep_src.items():
    loc, sky = compute_episode_localization(trigdat, src, dol_bg, f'GRB201104A_{lab}')
    p = np.maximum(sky.prob.astype(float).ravel(), 0.0)
    ep_maps[lab] = p / p.sum()

for e1, e2 in [('a', 'b'), ('b', 'c'), ('a', 'c')]:
    print(f'--- Pair {e1} -> {e2} ---')
    bf, sel = common.six_sky.overlap(np.array([ep_maps[e1], ep_maps[e2]]))
    common.six_sky.plot_maps(sel)"""),
        md("""### Evidence and odds

Joint (morphology + three-band colour) and independent three-band fits across all three episode pairs.
Episode pair `b → c` gives the highest posterior odds ($\\mathcal O^{\\rm L}_{\\rm U} = 1.66 \\times 10^{-3}$)."""),
        code("""fits = pd.read_csv(RES / 'additional_gbm_fits.csv')
odds = pd.read_csv(RES / 'additional_gbm_odds.csv')
display(fits[fits.event.str.startswith('GRB201104A')][
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC', 'ess_col_LC']
])
display(odds[odds.event.str.startswith('GRB201104A')][
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])"""),
        md("""### Observed aligned light curves and conditional shared fits"""),
        code("""for name in ['GRB201104A_ab', 'GRB201104A_bc', 'GRB201104A_ac']:
    display(Image(filename=str(PLOTS / f'{name}.png')))"""),
    ])

    # ------------------------------------------------------------------
    # 3. GRB 220627A (Fermi/GBM bn220627890 & bn220627901)
    # ------------------------------------------------------------------
    write_nb(HERE / 'GRB220627A.ipynb', [
        md("""# GRB 220627A (`bn220627890` & `bn220627901`) · double-trigger analysis

Two ~200 s *Fermi*/GBM emission triggers separated by ~956 s (official BCAT NaI detectors
`n0, n1, n3` for trigger 1 and `n3, n4, n6, n7, n8` for trigger 2; exact TTE + CTIME calibration,
12–294 keV) and official GBM HEALPix sky maps.

- **References:** Huang et al. (2022, `arXiv:2208.14333`); de Wet et al. (2023, *A&A* 677, A32); Levan et al. (2025, *Phil. Trans. R. Soc. A* 383)."""),
        code("""from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image
import common

RES = Path('results')
PLOTS = RES / 'light_curves'"""),
        md("""### Trigger sky localisations

Official *Fermi*/GBM HEALPix maps for `bn220627890` and `bn220627901` (50% solid, 90% dashed contours)."""),
        code("""m1 = common.load_healpix_ring(common.GBM_DIR / 'glg_healpix_all_bn220627890.fit')
m2 = common.load_healpix_ring(common.GBM_DIR / 'glg_healpix_all_bn220627901.fit')
bf, sel = common.six_sky.overlap(np.array([m1, m2]))
common.six_sky.plot_maps(sel)"""),
        md("""### Evidence and odds"""),
        code("""display(pd.read_csv(RES / 'GRB220627A_fit.csv')[
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC', 'ess_col_LC']
])
display(pd.read_csv(RES / 'GRB220627A_odds.csv')[
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])"""),
        md("""### Observed aligned light curve and conditional shared fit"""),
        code("""display(Image(filename=str(PLOTS / 'GRB220627A.png')))"""),
    ])

    # ------------------------------------------------------------------
    # 4. GRB 250702D / B / E (Fermi/GBM bn250702548 / 581 / 682)
    # ------------------------------------------------------------------
    write_nb(HERE / 'GRB250702BDE.ipynb', [
        md("""# GRB 250702D / GRB 250702B / GRB 250702E · triple-trigger analysis

Repeating *Fermi*/GBM transient across three triggers (`bn250702548`, `bn250702581`, `bn250702682`;
NaI detectors `n7, n8, n9, na, nb`; CTIME-calibrated 12–294 keV TTE on-source counts with tight
locally bracketed CTIME backgrounds). All three chronological pairs (`D→B`, `B→E`, `D→E`) are
evaluated as pairwise diagnostics against $H_U$.

- **References:** Neights et al. (2025, GCN 40931); Levan et al. (2025, `arXiv:2507.14286`)."""),
        code("""from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image
import common

RES = Path('results')
PLOTS = RES / 'light_curves'"""),
        md("""### Trigger sky localisations

Official *Fermi*/GBM HEALPix maps for `D→B`, `B→E`, and `D→E` (50% solid, 90% dashed contours)."""),
        code("""bns = {'D': 'bn250702548', 'B': 'bn250702581', 'E': 'bn250702682'}
maps = {k: common.load_healpix_ring(common.SSD_MULTI / bn / f'glg_healpix_all_{bn}.fit') for k, bn in bns.items()}
for a, b in [('D', 'B'), ('B', 'E'), ('D', 'E')]:
    print(f'--- Pair {a} -> {b} ---')
    bf, sel = common.six_sky.overlap(np.array([maps[a], maps[b]]))
    common.six_sky.plot_maps(sel)"""),
        md("""### Evidence and odds"""),
        code("""display(pd.read_csv(RES / 'GRB250702BDE_fits.csv')[
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC', 'ess_col_LC']
])
display(pd.read_csv(RES / 'GRB250702BDE_odds.csv')[
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])"""),
        md("""### Observed aligned light curves and conditional shared fits"""),
        code("""for name in ['GRB250702D_B', 'GRB250702B_E', 'GRB250702D_E']:
    display(Image(filename=str(PLOTS / f'{name}.png')))"""),
    ])

    # ------------------------------------------------------------------
    # 5. Unified comparison notebook across all 14 candidates
    # ------------------------------------------------------------------
    write_nb(HERE / 'comparison_all_candidates.ipynb', [
        md("""# Unified Summary: All 14 Within-Trigger & Repeating-Trigger Lensing Candidates

Combines the verified six *Fermi*/GBM within-trigger candidates from `../six_candidates/results/`
with all eight additional literature pairs analyzed in this directory:
- **GRB 950830** (`CGRO/BATSE 3770`, single trigger, ~0.40 s; $\\mathcal B_\\Omega = 1$ lower bound)
- **GRB 201104A** (`Fermi/GBM bn201104001`, single trigger, episodes `a/b`, `b/c`, `a/c`)
- **GRB 220627A** (`Fermi/GBM bn220627890` & `bn220627901`, double trigger, ~956 s)
- **GRB 250702D/B/E** (`Fermi/GBM bn250702548 / 581 / 682`, triple trigger, ~2.8–11.5 ks)"""),
        code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RES = Path('results')
df = pd.read_csv(RES / 'all_candidates_summary.csv')
olu95 = pd.read_csv(RES / 'GRB950830_olu_vs_bsky.csv')
j95 = olu95[(olu95['method'] == 'joint') & (olu95['B_sky'] == 1.0)].iloc[0]
df.loc[df['event'] == 'GRB950830', 'B_sky'] = 1.0
df.loc[df['event'] == 'GRB950830', 'OLU_joint'] = j95['OLU_ref']
df.loc[df['event'] == 'GRB950830', 'P_lens_joint'] = j95['P_lens_ref']
df = df.sort_values('OLU_joint', ascending=False).reset_index(drop=True)
display(df[['event', 'group', 'trigger_type', 'delay_s', 'ratio', 'B_sky', 'lnB_LC_joint', 'lnB_LC_3band', 'OLU_joint', 'P_lens_joint']])

fig, ax = plt.subplots(figsize=(8.0, 4.6), layout='constrained')
y = np.arange(len(df))
ax.axvline(0, color='0.6', ls=':', lw=0.9)
ax.hlines(y, df['lnB_LC_joint'], df['lnB_LC_3band'], color='#ccd4df', lw=1.2)
ax.scatter(df['lnB_LC_joint'], y, color='#087e78', s=32, zorder=3, label='Joint (morph + colour)')
ax.scatter(df['lnB_LC_3band'], y, color='#cc571d', s=32, zorder=3, label='Three-band')
ax.set_yticks(y, df['event'])
ax.invert_yaxis()
ax.set_xscale('symlog', linthresh=10)
ax.set(xlabel='ln BLU (light curve)', title='Light-curve Bayes factors across all 14 within-/repeating-trigger pairs')
ax.legend(frameon=False, loc='lower left')
ax.spines[['top', 'right']].set_visible(False)
plt.show()"""),
    ])
    print('Built 5 rich notebooks in', HERE)


if __name__ == '__main__':
    main()
