"""Rerun selection and both pilot fits for each trial. Save one row per completed trial."""
import json
import pandas as pd
from joblib import Parallel,delayed,parallel_config
import fitting as f
folder = f.HERE/'results'/'trials'

def run(event, trial):
    kind,_,seed,_,_ = trial
    path = folder/f'{event}_{kind}_{seed}.json'
    result = f.pilot_fit(event,*trial)
    path.write_text(json.dumps(result,default=float))
    print(path.stem,flush=True)

if __name__=='__main__':
    folder.mkdir(exist_ok=True)
    prepared = f.prepare()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        Parallel(n_jobs=5)(delayed(run)(e,t) for e in f.targets[::-1] for t in f.trials(e,prepared))
    for event in f.targets:
        scores = pd.DataFrame([json.loads(p.read_text()) for p in sorted(folder.glob(event+'*.json'))])
        f.false_alarms(scores)
        scores.to_csv(folder.parent/f'{event}_pilot.csv',index=False)
