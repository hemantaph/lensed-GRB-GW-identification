"""Compute both hypotheses, background corrections and one-year odds for each pair."""
from pathlib import Path
import json
from joblib import Parallel, delayed, parallel_config
import fitting as f
from odds import evidence, posterior
from sky import episode_maps, overlap

out = f.HERE/'results'

def fit_event(event):
    raw = f.load_raw(event)
    left,right,step = raw['bounds']
    fits = f.observed(event,raw)
    fit = evidence(event,raw,fits)
    sky_bf, _ = overlap(episode_maps(event))
    odds = posterior(fit,sky_bf)
    fit.to_csv(out/f'{event}_fit.csv',index=False)
    odds.to_csv(out/f'{event}_odds.csv')
    print(event, raw['bounds'], odds.iloc[0]['OLU time-sky-light'],flush=True)
    return event, dict(start=f.EVENTS[event]['start']+left/1000, width=(right-left)/1000,
                       dt_ms=step, delay=f.EVENTS[event]['delay'], active=raw['active'],
                       limited=raw['clipped'])

if __name__ == '__main__':
    with parallel_config(backend='loky',inner_max_num_threads=1):
        results = Parallel(n_jobs=4)(delayed(fit_event)(e) for e in f.targets[::-1])
    (out/'windows.json').write_text(json.dumps(dict(results), indent=2))
