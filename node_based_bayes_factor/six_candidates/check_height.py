"""Test the saturated conditional fit of GRB200716C at fixed grid step."""
import numpy as np
import pandas as pd
import fitting as f
import odds
from plot_light_curves import best_fit

if __name__ == '__main__':
    event = 'GRB200716C'
    out = f.HERE/'results'
    raw = f.load_raw(event)
    d = f.make_data(event, raw, f.summed(f.groups))
    sky = pd.read_csv(out/'joint_odds_verified.csv').set_index('event').loc[event,'BLU sky']
    rows = []
    for f.X_MAX, f.H in [(72.,49), (120.,81)]:
        if f.H == 49:
            fit = pd.read_csv(out/f'{event}_fit.csv').query("method=='joint'").iloc[0]
        else:
            z = f.morphology(d,f.H,f.R)
            z['event'] = event
            fit = odds.evidence(event,raw,[z]).iloc[0]
        peak = best_fit(event,fit)[-1].max()
        rows.append(dict(limit=f.X_MAX**2,peak=peak,lnB_light=fit.lnB_LC,
                         OLU=odds.PRIOR_ODDS*sky*np.exp(fit.lnB_pop)))
    table = pd.DataFrame(rows)
    table.to_csv(out/f'{event}_height.csv',index=False)
    print(table.to_string(index=False))
