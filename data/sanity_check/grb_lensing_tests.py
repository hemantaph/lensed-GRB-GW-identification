"""Shared, paper-agnostic tools for the GRB millilensing sanity checks.

This module only does *mechanics*: find/download Fermi-GBM TTE files, select
photons by detector / energy, bin them on arbitrary edges, fit polynomial
backgrounds and evaluate the two statistics used in

* Mukherjee & Nemiroff (2023, MNRAS 527 L132; 2024, MNRAS 529 L83)
* Zhao et al. (2025, ApJ 992 78)

Every *choice* (detectors, channels, windows, bin width, polynomial order,
background intervals, degrees of freedom) is made in the notebooks, separately
for each paper, so that it is visible next to the published numbers.

Conventions
-----------
* Times are seconds relative to the GBM trigger time (``TRIGTIME``).
* "counts" are raw TTE photon counts (no dead-time correction), which is what
  both papers compare.
* Light-curve chi^2 (Mukherjee & Nemiroff 2023, eq. 1)::

      chi2 = sum_t (r P1 - P2)^2 / (r^2 P1 + P2 + B1 + B2)

  with P = gross - background (net counts) and B the background counts.
* Significance: p = chi2.sf(chi2, dof) converted to an equivalent two-sided
  Gaussian sigma, sigma = Phi^{-1}(1 - p/2).  This reproduces the paper pairs
  "4.8 sigma <-> 0.00015 %" and "3.08 sigma <-> 99.793 %".
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import optimize
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

# --------------------------------------------------------------------------
# Data location
# --------------------------------------------------------------------------
DEFAULT_DATA_DIR = (
    "/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs"
)
DATA_DIR = Path(os.environ.get("MULTI_PEAK_DATA_DIR", DEFAULT_DATA_DIR)).expanduser()
HEASARC = "https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/bursts"

#: GBM trigger IDs of the six within-trigger candidates.
TRIGGERS = {
    "GRB081122A": "bn081122520",
    "GRB081126A": "bn081126899",
    "GRB090717A": "bn090717034",
    "GRB110517B": "bn110517573",
    "GRB200716C": "bn200716957",
    "GRB210812A": "bn210812699",
}

#: Nominal GBM CTIME channel boundaries (keV) quoted in Mukherjee & Nemiroff
#: (2023) Sec. 2: channel 1 = 4.5-11.8 keV, ..., channel 8 = 983.3-2000 keV.
CTIME_EDGES_KEV = np.array([4.5, 11.8, 26.9, 50.4, 101.6, 293.8, 537.8, 983.3, 2000.0])

#: GBM detector naming used in the paper tables (n10 -> na, n11 -> nb).
DET_ALIASES = {"n10": "na", "n11": "nb"}


def canonical_det(det: str) -> str:
    return DET_ALIASES.get(det, det)


# --------------------------------------------------------------------------
# File access
# --------------------------------------------------------------------------
def tte_path(trigger: str, det: str, download: bool = True) -> Path:
    """Return the local TTE file; download it from HEASARC if missing."""
    det = canonical_det(det)
    folder = DATA_DIR / trigger
    found = sorted(folder.glob(f"glg_tte_{det}_{trigger}_v*.fit"))
    if found:
        return found[-1]
    if not download:
        raise FileNotFoundError(f"No TTE file for {trigger} {det} in {folder}")
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    year = "20" + trigger[2:4]
    for version in range(0, 6):
        name = f"glg_tte_{det}_{trigger}_v{version:02d}.fit"
        url = f"{HEASARC}/{year}/{trigger}/current/{name}"
        resp = requests.get(url, timeout=120)
        if resp.status_code == 200:
            out = folder / name
            out.write_bytes(resp.content)
            return out
    raise FileNotFoundError(f"Could not download TTE for {trigger} {det}")


def ctime_path(trigger: str, det: str) -> Path | None:
    found = sorted((DATA_DIR / trigger).glob(f"glg_ctime_{canonical_det(det)}_{trigger}_v*.pha"))
    return found[-1] if found else None


@dataclass
class TTE:
    """Photon list of one detector (times relative to trigger)."""

    trigger: str
    det: str
    time: np.ndarray
    pha: np.ndarray
    e_min: np.ndarray  # per PHA channel (keV)
    e_max: np.ndarray
    tstart: float
    tstop: float
    file: str = ""

    @property
    def e_center(self) -> np.ndarray:
        return 0.5 * (self.e_min + self.e_max)

    def energy_mask(self, lo: float, hi: float) -> np.ndarray:
        """Photon mask for PHA channels whose centre lies in [lo, hi) keV."""
        ch_ok = (self.e_center >= lo) & (self.e_center < hi)
        return ch_ok[self.pha]

    def ctime_channel_mask(self, channel: int) -> np.ndarray:
        """Photon mask for one 1-based CTIME channel.

        CTIME channels are sums of contiguous 128-channel (CSPEC/TTE) PHA
        channels.  We use this detector's CTIME EBOUNDS if the CTIME file is
        on disk, otherwise the nominal boundaries quoted in the paper.
        """
        edges = ctime_edges(self.trigger, self.det)
        return self.energy_mask(edges[channel - 1], edges[channel])


@lru_cache(maxsize=None)
def ctime_edges(trigger: str, det: str) -> tuple:
    path = ctime_path(trigger, det)
    if path is None:
        return tuple(CTIME_EDGES_KEV)
    with fits.open(path) as hdul:
        eb = hdul["EBOUNDS"].data
        return tuple(np.r_[eb["E_MIN"], eb["E_MAX"][-1]].astype(float))


@lru_cache(maxsize=None)
def load_tte(trigger: str, det: str) -> TTE:
    path = tte_path(trigger, det)
    with fits.open(path) as hdul:
        trigtime = hdul[0].header["TRIGTIME"]
        eb = hdul["EBOUNDS"].data
        ev = hdul["EVENTS"].data
        time = np.asarray(ev["TIME"], float) - trigtime
        pha = np.asarray(ev["PHA"], int)
        hdr = hdul["EVENTS"].header
        order = np.argsort(time, kind="stable")
        return TTE(
            trigger, canonical_det(det), time[order], pha[order],
            np.asarray(eb["E_MIN"], float), np.asarray(eb["E_MAX"], float),
            hdr["TSTART"] - trigtime, hdr["TSTOP"] - trigtime, str(path),
        )


def detector_masks(trigger: str):
    """Return the GBM DET_MASK from TRIGDAT (detectors that triggered)."""
    found = sorted((DATA_DIR / trigger).glob(f"glg_trigdat_all_{trigger}_v*.fit"))
    if not found:
        return None
    mask = fits.getheader(found[-1], 0).get("DET_MASK", "")
    names = [f"n{i:x}" if i < 10 else ("na" if i == 10 else "nb") for i in range(12)] + ["b0", "b1"]
    return [n for n, bit in zip(names, mask) if bit == "1"]


# --------------------------------------------------------------------------
# Photon selections and binning
# --------------------------------------------------------------------------
@dataclass
class Selection:
    """A set of photon streams (one per detector x energy channel)."""

    label: str
    streams: dict = field(default_factory=dict)  # key -> sorted times

    @property
    def keys(self):
        return list(self.streams)

    def counts(self, edges: np.ndarray, keys=None) -> np.ndarray:
        """Counts in bins defined by ``edges`` (summed over the chosen keys)."""
        keys = self.keys if keys is None else keys
        total = np.zeros(len(edges) - 1)
        for k in keys:
            idx = np.searchsorted(self.streams[k], edges, side="left")
            total += np.diff(idx)
        return total

    def group(self, part: int):
        """Group keys by element ``part`` of the (det, channel) key tuples."""
        out = {}
        for k in self.keys:
            out.setdefault(k[part], []).append(k)
        return out


def select_ctime_channels(trigger: str, dets, channels, label="") -> Selection:
    """Photons of the listed detectors in the listed (1-based) CTIME channels."""
    sel = Selection(label or f"{trigger} {dets} ch{channels}")
    for det in dets:
        tte = load_tte(trigger, det)
        for ch in channels:
            sel.streams[(tte.det, ch)] = tte.time[tte.ctime_channel_mask(ch)]
    return sel


def select_energy_bands(trigger: str, dets, bands, label="") -> Selection:
    """Photons of the listed detectors in arbitrary keV bands ``[(lo, hi), ...]``."""
    sel = Selection(label or f"{trigger} {dets} {bands}")
    for det in dets:
        tte = load_tte(trigger, det)
        for lo, hi in bands:
            sel.streams[(tte.det, (lo, hi))] = tte.time[tte.energy_mask(lo, hi)]
    return sel


def regular_edges(start: float, duration: float, dt: float) -> np.ndarray:
    """Bin edges ``start + k dt`` covering ``duration`` (number of bins rounded)."""
    n = int(np.floor(duration / dt + 1e-6))
    return start + dt * np.arange(n + 1)


# --------------------------------------------------------------------------
# Polynomial background
# --------------------------------------------------------------------------
@dataclass
class PolyBackground:
    """Polynomial count-*rate* model fitted to binned counts.

    The fit uses the exact bin-integrated polynomial and weighted least
    squares with Poisson variances (iterated once on the model), so that it
    can be evaluated on *any* bin edges afterwards.
    """

    order: int
    intervals: list
    fit_dt: float
    t_ref: float = 0.0
    t_scale: float = 1.0
    coef: np.ndarray | None = None
    cov: np.ndarray | None = None
    red_chi2: float = np.nan
    n_fit_bins: int = 0

    def _design(self, lo, hi):
        x0 = (lo - self.t_ref) / self.t_scale
        x1 = (hi - self.t_ref) / self.t_scale
        k = np.arange(self.order + 1)
        return self.t_scale * (x1[:, None] ** (k + 1) - x0[:, None] ** (k + 1)) / (k + 1)

    def fit(self, times: np.ndarray):
        los, his = [], []
        for a, b in self.intervals:
            e = regular_edges(a, b - a, self.fit_dt)
            los.append(e[:-1]); his.append(e[1:])
        lo, hi = np.concatenate(los), np.concatenate(his)
        idx = np.searchsorted(times, np.r_[lo, hi])
        y = (idx[len(lo):] - idx[: len(lo)]).astype(float)
        allt = np.r_[lo, hi]
        self.t_ref = 0.5 * (allt.min() + allt.max())
        self.t_scale = max(0.5 * (allt.max() - allt.min()), 1.0)
        A = self._design(lo, hi)
        w = 1.0 / np.maximum(y, 1.0)
        for _ in range(3):
            Aw = A * np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(Aw, y * np.sqrt(w), rcond=None)
            model = A @ coef
            w = 1.0 / np.maximum(model, 1.0)
        self.coef = coef
        self.cov = np.linalg.inv((A * w[:, None]).T @ A)
        self.n_fit_bins = len(y)
        dof = max(len(y) - self.order - 1, 1)
        self.red_chi2 = float(np.sum((y - model) ** 2 * w) / dof)
        return self

    def counts(self, edges: np.ndarray) -> np.ndarray:
        edges = np.asarray(edges, float)
        return self._design(edges[:-1], edges[1:]) @ self.coef

    def rate(self, t):
        x = (np.asarray(t, float) - self.t_ref) / self.t_scale
        return np.polyval(self.coef[::-1], x)


@dataclass
class SummedBackground:
    """Sum of independent per-stream polynomial backgrounds."""

    parts: dict  # key -> PolyBackground

    def counts(self, edges, keys=None) -> np.ndarray:
        keys = list(self.parts) if keys is None else keys
        return sum(self.parts[k].counts(edges) for k in keys)

    def rate(self, t, keys=None):
        keys = list(self.parts) if keys is None else keys
        return sum(self.parts[k].rate(t) for k in keys)


def fit_backgrounds(sel: Selection, intervals, order: int, fit_dt: float = 1.024) -> SummedBackground:
    """Fit one polynomial per stream (detector x channel), as in the papers."""
    parts = {k: PolyBackground(order, list(intervals), fit_dt).fit(t) for k, t in sel.streams.items()}
    return SummedBackground(parts)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def sigma_from_p(p: float) -> float:
    """Two-sided Gaussian-equivalent significance of a p-value."""
    p = float(np.clip(p, 1e-300, 1.0))
    return float(norm.isf(p / 2.0))


def chi2_p_sigma(chi2: float, dof: int):
    if dof <= 0:
        return np.nan, np.nan
    p = float(chi2_dist.sf(chi2, dof))
    if p == 0.0:  # extreme tail: use log survival function
        p = float(np.exp(chi2_dist.logsf(chi2, dof)))
    return p, sigma_from_p(p)


def lc_chi2_terms(G1, B1, G2, B2, r):
    """Per-bin terms of Mukherjee & Nemiroff (2023) eq. (1)."""
    P1, P2 = G1 - B1, G2 - B2
    den = np.maximum(r**2 * P1 + P2 + B1 + B2, 1e-9)
    return (r * P1 - P2) ** 2 / den


@dataclass
class LightCurveModel:
    """Summed photon stream + summed background for the chi^2 test."""

    sel: Selection
    bkg: SummedBackground
    keys: list | None = None

    def gross(self, edges):
        return self.sel.counts(edges, self.keys)

    def background(self, edges):
        return self.bkg.counts(edges, self.keys)

    def net(self, edges):
        return self.gross(edges) - self.background(edges)

    def chi2(self, edges1, toffset, r):
        e2 = edges1 + toffset
        return float(np.sum(lc_chi2_terms(self.gross(edges1), self.background(edges1),
                                          self.gross(e2), self.background(e2), r)))

    def best_r(self, edges1, toffset, r_bounds=(0.01, 3.0)):
        G1, B1 = self.gross(edges1), self.background(edges1)
        e2 = edges1 + toffset
        G2, B2 = self.gross(e2), self.background(e2)
        f = lambda r: float(np.sum(lc_chi2_terms(G1, B1, G2, B2, r)))
        res = optimize.minimize_scalar(f, bounds=r_bounds, method="bounded",
                                       options={"xatol": 1e-5})
        return float(res.x), float(res.fun)

    def align(self, edges1, toffset_range, coarse_step, fine_steps=(1e-3, 1e-5),
              r_bounds=(0.01, 3.0)):
        """Grid-minimise chi^2 over (t_offset, r_echo).

        ``toffset_range`` = (lo, hi).  The grid is refined around the minimum
        down to the finest step (10 microsecond by default), mimicking the
        "shifted in multiples of microseconds" procedure of the papers.
        """
        lo, hi = toffset_range
        grid = np.arange(lo, hi + coarse_step / 2, coarse_step)
        vals = [self.best_r(edges1, t, r_bounds) for t in grid]
        i = int(np.argmin([v[1] for v in vals]))
        best_t, (best_r, best_c) = grid[i], vals[i]
        step = coarse_step
        for fine in fine_steps:
            grid = np.arange(best_t - step, best_t + step + fine / 2, fine)
            vals = [self.best_r(edges1, t, r_bounds) for t in grid]
            i = int(np.argmin([v[1] for v in vals]))
            if vals[i][1] <= best_c:
                best_t, (best_r, best_c) = grid[i], vals[i]
            step = fine
        return dict(toffset=float(best_t), r_echo=float(best_r), chi2=float(best_c))


def threshold_window(net, bkg, edges, k_sigma, peak_index=None):
    """Contiguous run of bins around the peak with net > k*sqrt(B).

    Returns (start, end, peak_index).  "sigma" is the Poisson sigma of the
    background fit in each bin, sqrt(B), as in "counts rose above the
    background fit by over 1 sigma".
    """
    sig = net / np.sqrt(np.maximum(bkg, 1.0))
    i = int(np.argmax(net)) if peak_index is None else int(peak_index)
    a = i
    while a - 1 >= 0 and sig[a - 1] > k_sigma:
        a -= 1
    b = i
    while b + 1 < len(net) and sig[b + 1] > k_sigma:
        b += 1
    return float(edges[a]), float(edges[b + 1]), i


def fwhm_window(net, edges, outermost: bool = True):
    """Bins around the peak with net >= max/2.

    When ``outermost=True`` (Jia & Qin 2005 convention for multi-peaked pulses),
    spans from the first bin >= max/2 to the last bin >= max/2 inside the
    supplied array.  When ``outermost=False``, stops at the first dip below
    max/2 on each side of the peak.
    """
    i = int(np.argmax(net))
    half = 0.5 * net[i]
    if outermost:
        above = np.flatnonzero(net >= half)
        a, b = int(above[0]), int(above[-1])
    else:
        a = i
        while a - 1 >= 0 and net[a - 1] >= half:
            a -= 1
        b = i
        while b + 1 < len(net) and net[b + 1] >= half:
            b += 1
    return float(edges[a]), float(edges[b + 1])


def ratio_with_error(P1, var1, P2, var2):
    r = P2 / P1
    err = np.abs(r) * np.sqrt(var2 / P2**2 + var1 / P1**2)
    return r, err


def window_counts(sel: Selection, bkg: SummedBackground, start, stop, keys):
    """Gross and background counts in [start, stop) for the given keys."""
    edges = np.array([start, stop], float)
    return float(sel.counts(edges, keys)[0]), float(bkg.counts(edges, keys)[0])


def background_variance(bkg: SummedBackground, start, stop, keys):
    """Variance of the fitted background counts in [start, stop) (fit error)."""
    var = 0.0
    for k in keys:
        part = bkg.parts[k]
        a = part._design(np.array([start]), np.array([stop]))[0]
        var += float(a @ part.cov @ a)
    return var
