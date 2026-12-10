"""Build detector-level empirical light curves from the bright GBM trigger catalogue."""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

BANK = Path('/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/single_trigger_template_bank')
DT = 0.016  # seconds


def templates_for(*analysed_triggers, bank=BANK):
    """Return the bank index excluding every supplied trigger (bn, GRB or digits)."""
    if not analysed_triggers:
        raise ValueError('Supply the trigger or both members of the pair being analysed.')
    index = pd.read_csv(bank / 'index.csv').set_index('trigger')
    held_out = ['bn' + str(t).lower().removeprefix('grb').removeprefix('bn') for t in analysed_triggers]
    return index.drop(index=held_out)


def read_detector(path, detector):
    with fits.open(path) as hdus:
        for hdu in hdus:
            if 'CHECKSUM' in hdu.header and hdu.verify_checksum() != 1:
                raise ValueError(f'Invalid FITS checksum in {path}')
        assert hdus[0].header['DETNAM'] == f'NAI_{int(detector[1:], 16):02d}'
        trigtime = hdus[0].header['TRIGTIME']
        events = hdus['EVENTS'].data
        t = events['TIME'].astype(float) - trigtime
        pha = events['PHA'].astype(int)
        bounds = hdus['EBOUNDS'].data
        mid = (bounds['E_MIN'] + bounds['E_MAX']) / 2
        channels = bounds['CHANNEL'][(mid >= 50) & (mid < 300)]
        overflow = bounds['CHANNEL'].max()
        intervals = hdus['GTI'].data
        gti = np.column_stack((intervals['START'], intervals['STOP'])) - trigtime
    assert len(channels) and np.all(gti[:, 1] > gti[:, 0])
    assert np.all(gti[1:, 0] >= gti[:-1, 1])
    good = np.zeros(len(t), dtype=bool)
    for lo, hi in gti:
        good |= (t >= lo) & (t < hi)
    return t[good], pha[good], channels, overflow, gti


def bin_detector(data, edges):
    t, pha, channels, overflow, gti = data
    exposure = np.zeros(len(edges) - 1)
    for lo, hi in gti:
        exposure += np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
    counts = np.histogram(t[np.isin(pha, channels)], edges)[0]
    # GBM dead time uses events in every channel, including overflow events.
    dead = np.histogram(t, edges, weights=np.where(pha == overflow, 10e-6, 2.6e-6))[0]
    return counts, np.maximum(exposure - dead, 0), exposure


def build_trigger(row, files, bank):
    detectors = files.detector.to_numpy(dtype=str)
    data = [read_detector(bank / f.file, f.detector) for f in files.itertuples()]
    first = min(d[-1][0, 0] for d in data)
    last = max(d[-1][-1, 1] for d in data)
    edges = np.arange(int(np.floor(first / DT)), int(np.ceil(last / DT)) + 1) * DT
    counts, live, exposure = [], [], []
    bg_counts, bg_live = [], []
    intervals = [(row.back_interval_low_start, row.back_interval_low_stop),
                 (row.back_interval_high_start, row.back_interval_high_stop)]
    assert intervals[0][1] <= intervals[1][0]
    for d in data:
        c, e, g = bin_detector(d, edges)
        assert c.sum() == np.count_nonzero(np.isin(d[1], d[2]))
        counts.append(c)
        live.append(e)
        exposure.append(g)
        total_c, total_e = 0, 0.
        for lo, hi in intervals:
            if hi > lo:
                # Keep the interval right-open even for an event exactly on its end.
                end = np.nextafter(float(hi), -np.inf)
                bc, be, _ = bin_detector(d, np.array([lo, end]))
                total_c += bc[0]
                total_e += be[0]
        bg_counts.append(total_c)
        bg_live.append(total_e)
    counts, live = np.asarray(counts, dtype=np.int32), np.asarray(live)
    bg_rate = np.divide(bg_counts, bg_live, out=np.full(len(data), np.nan), where=np.asarray(bg_live) > 0)
    rate = np.divide(counts, live, out=np.full(counts.shape, np.nan), where=live > 0)
    path = Path('templates') / (row.trigger_name + '.npz')
    np.savez_compressed(bank / path, trigger=row.trigger_name, detectors=detectors,
                        edges_s=edges, counts=counts, live_s=live, gti_exposure_s=exposure,
                        bg_counts=bg_counts, bg_live_s=bg_live, bg_intervals_s=intervals,
                        net_rate_hz=rate - bg_rate[:, None], t90_start_s=row.t90_start, t90_s=row.t90)
    return dict(trigger=row.trigger_name, file=str(path), detectors=' '.join(detectors),
                start_s=first, stop_s=last, t90_start_s=row.t90_start, t90_s=row.t90,
                min_background_live_s=min(bg_live))


def build(bank=BANK):
    catalogue = pd.read_csv(bank / 'catalogue.csv', dtype={'bcat_detector_mask': str})
    files = pd.read_csv(bank / 'tte_files.csv')
    assert catalogue.trigger_name.is_unique
    assert set(catalogue.trigger_name) == set(files.trigger)
    rows = []
    for row in catalogue.itertuples():
        subset = files.loc[files.trigger == row.trigger_name].sort_values('detector')
        expected = ['n' + d for d, bit in zip('0123456789ab', row.bcat_detector_mask) if bit == '1']
        assert list(subset.detector) == expected
        rows.append(build_trigger(row, subset, bank))
    pd.DataFrame(rows).to_csv(bank / 'index.csv', index=False)


if __name__ == '__main__':
    build()
