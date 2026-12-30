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
    return sgl.evaluate_pair_standard(r, idx, tte, pop, H_GRID, R_GRID, BG_DRAWS, COL_DRAWS)

if __name__ == '__main__':
    t0 = time.time()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        out = Parallel(n_jobs=8, verbose=5)(delayed(run_one_pair)(r) for r in sky_df.to_dict(orient='records'))
    R = pd.DataFrame(out).sort_values('ln_OLU_time_sky_light', ascending=False).reset_index(drop=True)
    R.insert(0, 'rank', np.arange(1, len(R)+1))
    R.to_csv('all_candidates_joint_results.csv', index=False)
    print(f'done {len(R)} pairs in {time.time()-t0:.0f}s')
    print(R[['rank','event','window_s','lnB_joint','OLU_time_sky_light','P_lens']].head(10).to_string())
