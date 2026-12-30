"""Rerun the joint light-curve fit for all candidate pairs with the standard window."""
import time
import numpy as np, pandas as pd
from joblib import Parallel, delayed, parallel_config
import short_grb_lib as sgl

pairs, idx, tte = sgl.load_bank_metadata()
pop = sgl.load_population()
sky_df = sgl.compute_sky_table(pairs)
H_GRID, R_GRID, BG_DRAWS, COL_DRAWS = 33, 31, 512, 256

def run_one_pair(r):
    d = sgl.build_pair_data(r['earlier_grb'], r['later_grb'], r['delay_days'], {}, idx, tte, dt=sgl.STANDARD_DT)
    res = sgl.evaluate_joint(d, pop, H=H_GRID, R=R_GRID, bg_draws=BG_DRAWS, col_draws=COL_DRAWS, seed=967)
    op = sgl.odds_and_probs(r['BLU_time_sky'], r['OLU_time_sky'], res['lnB_joint'])
    return dict(window_s=d['window'], event=d['pair'], earlier_grb=r['earlier_grb'], later_grb=r['later_grb'],
                delay_days=r['delay_days'], dt_ms=round(d['dt']*1000), lobe_adjusted=r['lobe_adjusted'],
                B_sky_used=r['B_sky_used'], B_time=r['B_time'], prior_odds=r['prior_odds'],
                BLU_time_sky=r['BLU_time_sky'], OLU_time_sky=r['OLU_time_sky'],
                lnB_morph=res['lnB_morph'], lnB_col=res['lnB_col'], lnB_joint=res['lnB_joint'],
                r_map_joint=res['r_map_joint'], shift_map_joint=res['shift_map_joint'],
                ess_bg_joint=res['ess_bg_joint'], ess_col=res['ess_col'], **op)

if __name__ == '__main__':
    t0 = time.time()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        out = Parallel(n_jobs=8, verbose=5)(delayed(run_one_pair)(r) for r in sky_df.to_dict(orient='records'))
    R = pd.DataFrame(out).sort_values('ln_OLU_time_sky_light', ascending=False).reset_index(drop=True)
    R.insert(0, 'rank', np.arange(1, len(R)+1))
    R.to_csv('all_candidates_joint_results.csv', index=False)
    print(f'done {len(R)} pairs in {time.time()-t0:.0f}s')
    print(R[['rank','event','window_s','lnB_joint','OLU_time_sky_light','P_lens']].head(10).to_string())
