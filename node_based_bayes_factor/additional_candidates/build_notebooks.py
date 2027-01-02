"""Build clean, self-contained Jupyter notebooks for each additional candidate and a unified summary."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return dict(cell_type='markdown', metadata={}, source=[line + '\n' for line in text.strip('\n').split('\n')])


def code(text: str) -> dict:
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=[line + '\n' for line in text.strip('\n').split('\n')])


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
    # 1. GRB 950830 (BATSE 3770)
    write_nb(HERE / 'GRB950830.ipynb', [
        md("""# GRB 950830 (CGRO/BATSE Trigger 3770) — Node-Based Millilensing Analysis

- **Instrument:** CGRO/BATSE LADs 5, 6, 7 (`tte_list_3770.fits.gz` photon arrivals + `tte_bfits_3770.fits.gz` bracketed background).
- **References:** Paynter et al. (2021, *Nature Astronomy* 5, 560); Mukherjee & Nemiroff (2024a, *MNRAS* 527, L132).
- **Method:** Physical spline node model (`common.py`, matching `six_candidates/fitting.py` and `short_grb_node_analysis/short_grb_lib.py`).
  Because each BATSE LAD has ~16× the collecting area of a *Fermi*/GBM NaI detector (2025 cm² vs 126 cm²),
  we report both the **NaI-equivalent area-scaled** primary fit (placing rates in the same prior regime as *Fermi*/GBM bursts)
  and the **native per-LAD** and **4-channel / 2 ms** sensitivity checks.
- **Note on Sky & Population Odds:** No HEALPix sky map exists for BATSE 3770, and the ~0.40 s subsecond delay is in the
  millilensing (IMBH) regime rather than the galaxy-scale LeR short-GRB population model. Light-curve Bayes factors
  ($\\ln \\mathcal B_{\\rm morph}$, $\\ln \\mathcal B_{\\rm col}$, $\\ln \\mathcal B_{\\rm LC}$) are the primary diagnostics."""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

RES = Path('results')
display(pd.read_csv(RES / 'GRB950830_fit.csv'))
display(pd.read_csv(RES / 'GRB950830_sensitivity.csv')[
    ['variant', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC']
])
display(Image(filename=str(RES / 'light_curves' / 'GRB950830.png')))"""),
    ])

    # 2. GRB 250702D/B/E
    write_nb(HERE / 'GRB250702BDE.ipynb', [
        md("""# GRB 250702D / GRB 250702B / GRB 250702E — Node-Based Analysis

- **Triggers:** `bn250702548` (D), `bn250702581` (B), `bn250702682` (E); *Fermi*/GBM NaI detectors `n7, n8, n9, na, nb`.
- **References:** GCN 40931; Neights et al. (2025); arXiv:2612.00755 (repeating ultra-long transient over ~11.5 ks).
- **Method:** Exact TTE on-source counts in CTIME-calibrated 3-band channels (`12–50`, `50–102`, `102–294` keV) paired with
  locally bracketed CTIME integer-count backgrounds (avoiding long-baseline orbital curvature) and official GBM HEALPix
  sky maps. All three chronological pairs (`D→B`, `B→E`, `D→E`) are evaluated as pairwise diagnostics against $H_U$."""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

RES = Path('results')
display(pd.read_csv(RES / 'GRB250702BDE_fits.csv')[
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']
])
display(pd.read_csv(RES / 'GRB250702BDE_odds.csv')[
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])
for name in ['GRB250702D_B', 'GRB250702B_E', 'GRB250702D_E']:
    display(Image(filename=str(RES / 'light_curves' / f'{name}.png')))"""),
    ])

    # 3. GRB 201104A
    write_nb(HERE / 'GRB201104A.ipynb', [
        md("""# GRB 201104A (`bn201104001`) — Node-Based Millilensing Analysis

- **Instrument:** *Fermi*/GBM official BCAT NaI detectors `n3, n4, n6, n7, n8` (TTE + CTIME calibration).
- **Reference:** Wang et al. (2022, `arXiv:2205.02982`, *"GRB 201104A: A 'Repetitive' Short Gamma-Ray Burst?"*).
- **Episodes:** Three sequential pulses (`a: [-0.1, 2.7] s`, `b: [2.7, 5.5] s`, `c: [5.5, 8.3] s`) tested across
  `a→b` (primary), `b→c`, and `a→c`, with episode-level GDT-Fermi DoL sky maps from TRIGDAT."""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

RES = Path('results')
fits = pd.read_csv(RES / 'additional_gbm_fits.csv')
odds = pd.read_csv(RES / 'additional_gbm_odds.csv')
display(fits[fits.event.str.startswith('GRB201104A')][
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']
])
display(odds[odds.event.str.startswith('GRB201104A')][
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])
for name in ['GRB201104A_ab', 'GRB201104A_bc', 'GRB201104A_ac']:
    display(Image(filename=str(RES / 'light_curves' / f'{name}.png')))"""),
    ])

    # 4. GRB 220627A
    write_nb(HERE / 'GRB220627A.ipynb', [
        md("""# GRB 220627A (`bn220627890` & `bn220627901`) — Node-Based Analysis

- **Instrument:** *Fermi*/GBM official BCAT NaI detectors (`n0, n1, n3` for trigger 1; `n3, n4, n6, n7, n8` for trigger 2),
  exact TTE + CTIME calibration, and official GBM HEALPix sky maps ($\\mathcal B_\\Omega = 65.45$).
- **References:** GCN 32288; Huang et al. (2022, `arXiv:2208.14333`); de Wet et al. (2023); Levan et al. (2025, `arXiv:2503.19977` Table 1).
- **Context:** Two distinct ~200 s episodes separated by ~956 s (initially hypothesized as strong lensing, later classified as
  an ultra-long GRB at $z = 3.084$ after *Fermi*-LAT detected GeV photons only in Episode 1)."""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

RES = Path('results')
display(pd.read_csv(RES / 'GRB220627A_fit.csv')[
    ['event', 'method', 'delay_s', 'ratio', 'boundary', 'lnB_morph_LC', 'lnB_colour_LC', 'lnB_LC', 'ess_bg_LC']
])
display(pd.read_csv(RES / 'GRB220627A_odds.csv')[
    ['event', 'method', 'time_delay_s', 'BLU_time', 'BLU_sky', 'lnB_LC', 'OLU_time_sky_light', 'P_lens']
])
display(Image(filename=str(RES / 'light_curves' / 'GRB220627A.png')))"""),
    ])

    # 5. Unified comparison notebook across six_candidates + additional_candidates
    write_nb(HERE / 'comparison_all_candidates.ipynb', [
        md("""# Unified Summary: All Within-Trigger & Repeated-Trigger Lensing Candidates

Combines the verified six *Fermi*/GBM within-trigger candidates from `../six_candidates/results/`
with all additional candidates analyzed in this directory:
- **GRB 950830** (`CGRO/BATSE 3770`, single trigger, ~0.40 s)
- **GRB 201104A** (`Fermi/GBM bn201104001`, single trigger, episodes a/b/c)
- **GRB 220627A** (`Fermi/GBM bn220627890` & `bn220627901`, double trigger, ~956 s)
- **GRB 250702D/B/E** (`Fermi/GBM bn250702548 / 581 / 682`, triple trigger, ~2.8–11.5 ks)"""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import display

RES = Path('results')
display(pd.read_csv(RES / 'all_candidates_summary.csv'))"""),
    ])
    print('Built 5 notebooks in', HERE)


if __name__ == '__main__':
    main()
