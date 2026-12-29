"""Read GBM TTE and build the fixed raw count arrays. Times relative to TRIGTIME."""

from pathlib import Path
import csv, hashlib, urllib.request, json
import numpy as np
from astropy.io import fits
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent


# Local channels C1,...,C4 refer to the four retained channels in increasing energy.
# The paper numbers GBM channels from 1. FITS numbers them from 0.
def edges_for(k, r, e):
    meta = next(
        z
        for z in csv.DictReader(open(ROOT / "calibration.csv"))
        if z["event"] == r["event"] and z["det"] == r["det"]
    )
    file = ROOT / "ctime" / meta["name"]
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(meta["url"], file)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["sha256"]
    ct = fits.getdata(file, "EBOUNDS")
    assert np.array_equal(ct["CHANNEL"], np.arange(8))
    start = 1 if k == "110517B" else 2
    bounds = np.array(ct["E_MIN"][start : start + 5], dtype=float)
    assert np.all(np.isin(bounds, e["E_MIN"]))
    return bounds


# [start of first spline support, nominal delay, fine bin, off-source blocks 1 and 2]
CONFIG = {
    "081122A": [-2, 13.8, 0.040, [[-23, -3], [7, 10]], [[10, 11], [27, 50]]],
    "081126A": [-3.776, 30.379, 0.064, [[-24, -5], [10, 17]], [[17, 24], [55, 85]]],
    "090717A": [-3.0, 42.3, 0.128, [[-27, -5], [24, 29]], [[29, 36], [72, 100]]],
    "110517B": [-3.0, 16.6, 0.064, [[-27, -5], [10, 11]], [[11, 12], [30, 58]]],
    "200716C": [-0.25, 1.91, 0.006, [[-18, -10], [12, 20]], [[-10, -2], [20, 28]]],
    "210812A": [-2.0, 33.1, 0.056, [[-25, -4], [11, 16]], [[16, 24], [49, 78]]],
}
WIDE = {
    "081122A": [-2.7, 13.8, 0.048, [[-23, -4], [7.4, 9.5]], [[9.5, 10.4], [27, 50]]],
    "081126A": [-4.2, 30.379, 0.072, [[-24, -5.5], [11, 17]], [[17, 24], [55, 85]]],
    "090717A": [-4.0, 42.3, 0.14, [[-27, -6], [25, 29]], [[29, 36], [72, 100]]],
    "110517B": [-5.0, 15.952, 0.072, [[-30, -19], [27, 40]], [[-19, -7], [40, 58]]],
    "200716C": [-0.38, 1.91, 0.008, [[-18, -10], [12, 20]], [[-10, -2], [20, 28]]],
    "210812A": [-3.0, 33.1, 0.064, [[-25, -5], [11, 16]], [[16, 24], [49, 78]]],
}


def process(k, folder, config=CONFIG, foldername="data"):
    start, delay, dt, off1, off2 = config[k]
    rows = [
        r
        for r in csv.DictReader(open(ROOT / "manifest.csv"))
        if r["event"] == "GRB" + k
    ]
    data = []
    channels = {}
    for r in rows:
        f = folder / r["name"]
        if not f.exists():
            folder.mkdir(exist_ok=True, parents=True)
            urllib.request.urlretrieve(r["url"], f)
        assert hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]
        with fits.open(f) as h:
            trig = h[0].header["TRIGTIME"]
            e = h["EBOUNDS"].data
            mid = (e["E_MIN"] + e["E_MAX"]) / 2
            assert np.array_equal(e["CHANNEL"], np.arange(128))
            g = h["GTI"].data
            gt = np.array([g["START"] - trig, g["STOP"] - trig]).T
            p = h["EVENTS"].data["PHA"].astype(int)
            t = h["EVENTS"].data["TIME"] - trig
            assert (p >= 0).all() and (p < 128).all()
            bounds = edges_for(k, r, e)
            # Each event receives its detector's channel before detector summation.
            local = np.searchsorted(bounds, mid, side="right")
            chans = [np.where((local == j) | (local == j + 1))[0] for j in (1, 3)]
            assert (
                len(np.intersect1d(chans[0], chans[1])) == 0
                and chans[0][-1] + 1 == chans[1][0]
            )
            channels[r["det"]] = [
                dict(
                    first=int(c[0]),
                    last=int(c[-1]),
                    lo=float(e["E_MIN"][c[0]]),
                    hi=float(e["E_MAX"][c[-1]]),
                )
                for c in chans
            ]
            data.append((t, p, local[p], gt))

    def hist(edges):
        live = np.zeros(len(edges) - 1)
        c = np.zeros((2, len(live)), int)
        for t, p, E, gt in data:
            assert any(a <= edges[0] and b >= edges[-1] for a, b in gt)
            sel = (t >= edges[0]) & (t < edges[-1])
            tc = t[sel]
            pc = p[sel]
            ec = E[sel]
            live += (
                np.diff(edges)
                - np.histogram(tc, edges, weights=np.where(pc == 127, 10.4e-6, 2.6e-6))[
                    0
                ]
            )
            for j, (lo, hi) in enumerate([(1, 3), (3, 5)]):
                c[j] += np.histogram(tc[(ec >= lo) & (ec < hi)], edges)[0]
        assert np.all(live > 0)
        return np.c_[(edges[1:] + edges[:-1]) / 2, live, c.T]

    out = {}
    for i, (s, regions) in enumerate([(start, off1), (start + delay, off2)]):
        on = hist(s + dt * np.arange(-12, 205))
        off = np.vstack(
            [
                hist(np.linspace(a, b, 1 + int(np.ceil((b - a) / 0.25))))
                for a, b in regions
            ]
        )
        out["on" + str(i)] = on
        out["off" + str(i)] = off
        print(
            k,
            i,
            "counts",
            on[:, 2:].sum(0),
            "max dead",
            round(1 - on[:, 1].min() / (len(rows) * dt), 4),
        )
    out["dt"] = dt
    out["delay"] = delay
    out["ndet"] = len(rows)
    np.savez(ROOT / foldername / f"{k}.npz", **out)
    return channels


if __name__ == "__main__":
    import sys

    for nm, cfg in [("data", CONFIG), ("wide_data", WIDE)]:
        (ROOT / nm).mkdir(exist_ok=True)
        ch = {
            k: process(
                k, Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "raw", cfg, nm
            )
            for k in cfg
        }
        (ROOT / nm / "channels.json").write_text(json.dumps(ch, indent=2))
        (ROOT / nm / "windows.json").write_text(json.dumps(cfg, indent=2))
