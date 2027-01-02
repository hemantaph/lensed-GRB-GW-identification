"""Leave the target burst out and score each other single-trigger episode once."""
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from run_grb210812a_expanded_controls import gbm_templates, f, OUT, bat
import run_grb950830_controls as controls


def save_scores(event, rows, expected):
    scores = pd.DataFrame(rows)
    donors = scores[scores.kind == 'donor']
    observed = scores[scores.kind == 'data']
    assert len(observed) == 1 and donors.donor.is_unique and set(donors.donor) == expected
    assert donors[['joint', 'multiband', 'retained']].notna().all().all()
    scores.to_csv(OUT / f'{event}_single_trigger_episode_scores.csv', index=False)
    for method in ('joint', 'multiband'):
        above = donors[method] >= observed.iloc[0][method]
        kept = donors.retained >= 0.8
        print(event, method, 'all', above.sum(), len(donors),
              'retention >= 0.8', (above & kept).sum(), kept.sum(), flush=True)


if __name__ == '__main__':
    wide, templates = f.prepare()
    templates.update(gbm_templates())
    batse = controls.build_wide_batse(bat.load_batse_3770_photons(), bat.LAD_TO_NAI_AREA)
    pulse1, pulse2 = controls.fit_batse_templates(batse, 72.)
    donors = [dict(trigger=f'{name} ep{ep+1}', template=rates)
              for (name, ep), rates in templates.items()]
    assert len(donors) == 15
    with parallel_config(backend='loky', inner_max_num_threads=1):
        trials = controls.make_trials(batse, pulse1, pulse2, donors)
        rows = Parallel(n_jobs=5)(delayed(controls.run_one_trial)(
            'single_trigger_episodes', *trial, 72., 25, 21, 512, 128) for trial in trials)
        save_scores('GRB950830', rows, {d['trigger'] for d in donors})

        event = 'GRB210812A'
        original = pd.read_csv(f.HERE / 'results' / f'{event}_pilot.csv')
        templates['GRB950830', 0] = pulse1
        templates['GRB950830', 1] = pulse2
        expected = {f'{name} ep{ep+1}' for name, ep in templates if name != event}
        added = expected - set(original.loc[original.kind == 'donor', 'donor'])
        assert len(expected) == 15 and len(added) == 5
        trials = f.trials(event, (wide, templates))
        rows = Parallel(n_jobs=5)(delayed(f.pilot_fit)(event, *trial)
                                  for trial in trials if trial[1] in added)
        save_scores(event, original.to_dict('records') + rows, expected)
