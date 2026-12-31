"""Joint-odds sensitivity to bin width and conditioning on a localization mode."""
import numpy as np
import pandas as pd
import fitting as f
import odds
from sky import episode_maps, overlap

if __name__ == '__main__':
    event = 'GRB210812A'
    maps = episode_maps(event)
    selected, _ = overlap(maps)
    full = maps.shape[1]*(maps[0] @ maps[1])
    out = f.HERE/'results'
    rows = []
    for refine in [1,2]:
        raw = f.load_raw(event,refine)
        if refine == 1:
            fit = pd.read_csv(out/f'{event}_fit.csv').query("method=='joint'").iloc[0]
        else:
            data = f.make_data(event,raw,f.summed(f.groups))
            z = f.morphology(data,f.H,f.R)
            z['event'] = event
            fit = odds.evidence(event,raw,[z]).iloc[0]
        for label,sky in [('selected',selected),('full',full)]:
            o = odds.PRIOR_ODDS * sky * np.exp(fit.lnB_pop)
            rows.append(dict(dt_ms=1000*raw['dt'],sky=label,B_sky=sky,delay=fit.delay,
                             lnB_light=fit.lnB_LC,lnB_pop=fit.lnB_pop,OLU=o,P_lens=o/(1+o)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'GRB210812A_sensitivity.csv',index=False)
    print(frame.to_string(index=False))
