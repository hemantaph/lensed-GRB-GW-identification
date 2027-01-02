"""Generate paper-style aligned broadband and three-band figures for GRB 950830."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ADD_DIR = REPO / 'node_based_bayes_factor' / 'additional_candidates'
sys.path[:0] = [str(HERE), str(ADD_DIR)]

import common
import run_batse_grb950830 as bat
from plot_aligned_light_curves import node_scores, plot_aligned
from plot_multiband_followup import plot_bands


def main():
    raw = bat.load_batse_3770_photons()
    d_multi = bat.build_batse_dataset(
        raw, include_ch4=False, dt_ms=4, ep1_start=-0.080,
        width_ms=288, delay0=0.400, area_scale=bat.LAD_TO_NAI_AREA,
    )
    d_sum = common.to_summed(d_multi, '25-320 keV')

    fit_df = pd.read_csv(ADD_DIR / 'results' / 'GRB950830_fit.csv').set_index('method')
    jrow = fit_df.loc['joint']
    mrow = fit_df.loc['multiband']
    fa_df = pd.read_csv(ADD_DIR / 'results' / 'GRB950830_false_alarms.csv')
    fa_row = fa_df[(fa_df['suite'] == 'NaIeq16x_auto_natural') & (fa_df['method'] == 'joint')].iloc[0]

    bg_sum = common.backgrounds(d_sum, order=1)[0]
    x = np.linspace(0.0, 72.0, 49)
    h = x * x
    grid = d_sum['grid']
    shift = int(jrow['shift_bins'])
    ratio = float(jrow['ratio'])

    scores = node_scores(d_sum, bg_sum, shift, ratio, x, common.SMOOTH)
    best_n = grid['nodes'][int(scores.argmax())]
    prior = common.markov_prior(best_n, x, common.SMOOTH * grid['scale'], grid)
    segs = [
        common.segment_loglik(on['N'][0], on['E'], bg_sum[i], best_n, h,
                              [1.0, ratio][i], i * shift, grid['support'], grid)
        for i, on in enumerate(d_sum['on'])
    ]
    heights = common.modal_heights(common.join(*segs), prior, h)

    plot_aligned(
        d_sum, bg_sum, heights, shift, ratio, [0.0, float(jrow['delay_s'])],
        ['Episode 1', 'Episode 2, scaled'],
        'GRB950830', '25–320', 'main_aligned_grb950830.pdf',
        scores=scores,
        annotation=(float(np.exp(jrow['lnB_LC'])), int(fa_row['false_alarms_ge_obs']), int(fa_row['trials'])),
    )

    bg_multi = common.backgrounds(d_multi, order=1)
    plot_bands(
        'GRB950830', d_multi, bg_multi, x, common.SMOOTH,
        int(mrow['shift_bins']), float(mrow['ratio']),
        [0.0, float(mrow['delay_s'])], ['25–60 keV', '60–110 keV', '110–320 keV'],
        'multiband_grb950830.pdf',
    )
    print('Regenerated main_aligned_grb950830.pdf and multiband_grb950830.pdf')


if __name__ == '__main__':
    main()
