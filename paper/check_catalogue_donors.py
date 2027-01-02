"""Use each eligible burst from the remaining screened pairs once as a donor."""
from functools import lru_cache
import json
from pathlib import Path
import sys

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
DISTINCT = PAPER.parent/'short_grb_node_analysis'
sys.path.insert(0,str(DISTINCT))
import short_grb_lib as lib


@lru_cache(maxsize=1)
def inputs():
    _, index, tte = lib.load_bank_metadata()
    return index,tte,lib.load_population()


def pair_data(row):
    idx,tte,_ = inputs()
    bounds = int(row['left_ms']),int(row['right_ms']),int(row['dt_ms'])
    return lib.build_pair_data(row['earlier_grb'],row['later_grb'],row['delay_days'],
                               {},idx,tte,bounds=bounds)


def pilot(d):
    _,_,pop = inputs()
    joint = lib.evaluate_joint(d,pop,H=25,R=21,bg_draws=512,col_draws=128,seed=967)
    multi = lib.evaluate_multiband(d,pop,H=25,R=21,bg_draws=512,seed=968,run_ml=False)
    return dict(lnB_joint=joint['lnB_joint'],lnB_multiband=multi['lnB_multi'])


def donor_trial(i, name, row, episode, targets):
    donor = pair_data(row)
    template = lib.fit_independent_3band(donor,episode)
    rows = []
    for rank,(data,first,second) in targets.items():
        seed = 8670+2*i+rank-1
        simulation = lib.make_synthetic_pair(data,first,second,template,donor['dt'],seed)
        rows.append(dict(rank=rank,donor=name,source_pair_rank=row['rank'],
                         source_episode=episode+1,seed=seed,**pilot(simulation)))
    return rows


def main():
    pairs = pd.read_csv(DISTINCT/'all_candidates_joint_results.csv',float_precision='round_trip')
    pool = pairs.sort_values('rank').query('rank > 2')
    assert len(pairs)==61 and len(pool)==59
    targets, observed = {}, {}
    excluded = set()
    for rank in (1,2):
        saved = json.loads(next(DISTINCT.glob(f'top{rank}_*_summary.json')).read_text())
        excluded.update([saved['earlier_grb'],saved['later_grb']])
        data = pair_data(saved)
        targets[rank] = (data, *(lib.fit_independent_3band(data,i) for i in (0,1)))
        observed[rank] = pilot(data)
        published = pd.read_csv(PAPER/f'distinct_{rank}_followup.csv').iloc[0]
        np.testing.assert_allclose(list(observed[rank].values()),
                                   [published.observed_joint,published.observed_multi],atol=1e-7,rtol=0)
    # A burst can occur in multiple pairs. Take the window from its highest-ranked pair.
    donors = {}
    for row in pool.to_dict('records'):
        for i,key in enumerate(['earlier_grb','later_grb']):
            name = row[key]
            if name not in excluded and name not in donors:
                donors[name] = row,i
    print(f'{len(pool)} pairs, {len(donors)} unique eligible donors',flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        scored = Parallel(n_jobs=7,verbose=10)(
            delayed(donor_trial)(i,name,row,episode,targets)
            for i,(name,(row,episode)) in enumerate(donors.items()))
    scores = pd.DataFrame([row for pair in scored for row in pair])
    for rank, group in scores.groupby('rank'):
        assert group.donor.is_unique and len(group)==len(donors)
        group.to_csv(PAPER/f'distinct_{rank}_catalogue_donor_scores.csv',index=False)
        n_joint = int((group.lnB_joint>=observed[rank]['lnB_joint']).sum())
        n_multi = int((group.lnB_multiband>=observed[rank]['lnB_multiband']).sum())
        summary = pd.read_csv(PAPER/f'distinct_{rank}_followup.csv')
        summary['exceeds_joint'], summary['exceeds_multi'], summary['trials'] = n_joint,n_multi,len(group)
        summary.to_csv(PAPER/f'distinct_{rank}_catalogue_followup.csv',index=False)
        print(rank,n_joint,n_multi,len(group),flush=True)


if __name__ == '__main__':
    # Load the workers from an importable module so their cache is process-local.
    from check_catalogue_donors import main as run

    run()
