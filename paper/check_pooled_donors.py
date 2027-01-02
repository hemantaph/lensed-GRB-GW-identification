"""Score 91 catalogue bursts and 15 non-self episode profiles for each target."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

import check_catalogue_donors as cat

ADD = cat.PAPER.parent / 'node_based_bayes_factor' / 'additional_candidates'
sys.path.insert(0, str(ADD))
from run_single_trigger_episode_controls import gbm_templates, controls, bat, f

TARGETS = ['090819607 / 090924625', '150901924 / 150923297', 'GRB210812A', 'GRB950830']


def catalogue_profile(entry, pairs):
    data = cat.pair_data(pairs.loc[entry.source_pair_rank])
    profile = cat.lib.fit_independent_3band(data, entry.source_episode - 1)
    return np.repeat(profile, round(data['dt'] / .002), axis=1)


def score_pair(name, profile, seed, target):
    data, first, second = target
    trial = cat.lib.make_synthetic_pair(data, first, second, profile, .002, seed)
    result = cat.pilot(trial)
    return dict(donor=name, seed=seed, joint=result['lnB_joint'], multiband=result['lnB_multiband'])


def main():
    pairs = pd.read_csv(cat.DISTINCT / 'all_candidates_joint_results.csv').set_index('rank')
    existing = pd.read_csv(cat.PAPER / 'distinct_1_catalogue_donor_scores.csv')
    wide, episodes = f.prepare()
    episodes.update(gbm_templates())
    assert len(episodes) == 15 and len(existing) == existing.donor.nunique() == 91
    scores = []
    counts = []

    def record(target, catalogue, episode, threshold):
        for frame, pool in [(catalogue, 'catalogue'), (episode, 'episode')]:
            frame = frame[['donor', 'seed', 'joint', 'multiband']].copy()
            frame['pool'] = pool
            frame['candidate'] = target
            scores.append(frame)
        group = pd.concat(scores[-2:])
        assert len(catalogue) == 91 and len(episode) == 15 and group.donor.nunique() == 106
        assert np.isfinite(group[['joint', 'multiband']]).all().all()
        for method in ('joint', 'multiband'):
            above = group[method] >= threshold[method]
            counts.append(dict(candidate=target, method=method, threshold=threshold[method],
                               catalogue=int((above & (group.pool == 'catalogue')).sum()),
                               episode=int((above & (group.pool == 'episode')).sum()),
                               false_alarms=int(above.sum()), donors=len(group)))
        print(counts[-2:], flush=True)

    for rank in (1, 2):
        src = pd.read_csv(cat.PAPER / f'distinct_{rank}_catalogue_donor_scores.csv')
        assert src.donor.equals(existing.donor)
        src = src.rename(columns={'lnB_joint':'joint', 'lnB_multiband':'multiband'})
        data = cat.pair_data(json.loads(next(cat.DISTINCT.glob(f'top{rank}_*_summary.json')).read_text()))
        target = data, *(cat.lib.fit_independent_3band(data, ep) for ep in (0, 1))
        added = Parallel(n_jobs=6)(delayed(score_pair)(f'{name} ep{ep+1}', profile,
                                   60100 + rank*100 + i, target)
                                   for i, ((name, ep), profile) in enumerate(episodes.items()))
        saved = pd.read_csv(cat.PAPER / f'distinct_{rank}_catalogue_followup.csv').iloc[0]
        record(TARGETS[rank-1], src, pd.DataFrame(added),
               dict(joint=saved.observed_joint, multiband=saved.observed_multi))

    profiles = Parallel(n_jobs=6)(delayed(catalogue_profile)(entry, pairs)
                                 for entry in existing.itertuples())
    batse = controls.build_wide_batse(bat.load_batse_3770_photons(), bat.LAD_TO_NAI_AREA)
    first, second = controls.fit_batse_templates(batse, 72.)
    for target in TARGETS[2:]:
        saved = pd.read_csv(ADD / 'results' / f'{target}_single_trigger_episode_scores.csv')
        threshold = saved[saved.kind == 'data'].iloc[0]
        if target == 'GRB210812A':
            # Keep existing episode templates first, preserving their seed assignments.
            templates = dict(episodes)
            templates.update({("GRB950830", 0): first, ("GRB950830", 1): second})
            templates.update({(name, 0): profile for name, profile in zip(existing.donor, profiles)})
            trials = f.trials(target, (wide, templates))
            names = {name + ' ep1' for name in existing.donor}
            rows = Parallel(n_jobs=6)(delayed(f.pilot_fit)(target, *tr)
                                     for tr in trials if tr[0] == 'donor' and tr[1] in names)
            for row in rows:
                row['donor'] = row['donor'].removesuffix(' ep1')
        else:
            donors = [dict(trigger=name, template=profile) for name, profile in zip(existing.donor, profiles)]
            trials = controls.make_trials(batse, first, second, donors, seed_base=63000)
            rows = Parallel(n_jobs=6)(delayed(controls.run_one_trial)(
                'catalogue', *tr, 72., 25, 21, 512, 128) for tr in trials if tr[0] == 'donor')
        record(target, pd.DataFrame(rows), saved[saved.kind == 'donor'], threshold)
    pd.concat(scores).to_csv(cat.PAPER / 'pooled_donor_scores.csv', index=False)
    pd.DataFrame(counts).to_csv(cat.PAPER / 'pooled_donor_fractions.csv', index=False)


if __name__ == '__main__':
    with parallel_config(backend='loky', inner_max_num_threads=1):
        main()
