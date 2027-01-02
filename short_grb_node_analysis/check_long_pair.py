"""Appendix C. Retain the long-burst time grid and apply the one-year population."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import short_grb_lib as lib

here = Path(__file__).resolve().parent
sys.path.append(str(here.parent/'GRB251115A_GRB251214B'))
import pair

if __name__ == '__main__':
    curves,maps,delay = pair.read_pair()
    d = pair.bin_data(curves,delay)
    result = lib.evaluate_joint(d,lib.load_population(),H=49,R=41,bg_draws=4096,col_draws=1000)
    sky = lib.isolate_overlapping_lobe(*maps)
    timing,prior = lib.one_year_timing(delay/86400)
    light = np.exp(result['lnB_joint'])
    o = prior*timing.item()*sky['B_sky_lobe']
    row = dict(delay_days=delay/86400,prior=prior,B_time=timing.item(),B_sky=sky['B_sky_lobe'],
               lnB_morph=result['lnB_morph'],lnB_colour=result['lnB_col'],B_light=light,
               O_time_sky=o,OLU=o*light)
    print(row)
    pd.DataFrame([row]).to_csv(here/'long_pair_check.csv',index=False)
