"""
Galaxy lens & host galaxy association library for lensed GRB candidates.

Implements:
1. Fermi-GBM HEALPix sky-map loading, 90% credible region intersection
   (R90_1 & R90_2), and joint lensed-hypothesis sky posterior p_joint(Omega).
2. `lenscat` crossmatching and angular near-duplicate flagging.
3. KDE priors built from `ler` detectable lensed (60_600sigma, n_det == 2)
   and detectable unlensed short-GRB populations, supporting both marginal
   and delay-conditioned priors over (zl, sigma, theta_E, zs).
4. Per-lens association Bayes factors B_assoc^lens(k) = B_sky|L * B_zl * B_sigma,
   catalog-marginalized incremental Bayes factor B_lens^cat(f_cat), and
   host-galaxy association Bayes factor B_assoc^host(Omega_h, z_h).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import healpy as hp
import lenscat
import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.integrate import quad
from scipy.stats import gaussian_kde

# Cosmology matching data/ler_data/ler_params.json
LER_COSMOLOGY = FlatLambdaCDM(H0=70.0, Om0=0.3)
C_KM_S = 299792.458
RAD_TO_ARCSEC = 206264.80624709636
SR_TO_DEG2 = (180.0 / math.pi) ** 2
FULL_SKY_DEG2 = 4.0 * math.pi * SR_TO_DEG2

# Field early-type galaxy velocity dispersion function (ler_params.json: velocity_dispersion_ewoud)
VDF_ALPHA = 0.94
VDF_BETA = 1.85
VDF_SIGMA_STAR = 113.78
VDF_SIGMA_MIN = 60.0
VDF_SIGMA_MAX = 600.0


def parse_zlens(val) -> float:
    """Parse numeric redshift from lenscat zlens string (including '|'-merged values)."""
    s = str(val).strip()
    if not s or s in {"-", "nan", "None", "measured", "observed", "not measured"}:
        return np.nan
    vals = []
    for part in s.split("|"):
        p = part.strip().rstrip("?").strip()
        if not p or p in {"-", "nan", "None", "measured", "observed", "not measured"}:
            continue
        try:
            v = float(p)
            if np.isfinite(v) and v > 0.0:
                vals.append(v)
        except ValueError:
            pass
    return float(np.mean(vals)) if vals else np.nan


def load_gbm_healpix_map(path: Path) -> Dict[str, np.ndarray]:
    """
    Load a Fermi-GBM HEALPix sky map in NESTED ordering.

    Returns a dict with:
      - nside: int
      - prob: per-pixel probability (sums to 1)
      - density: dimensionless sky density p(Omega | d) / (1 / 4pi) = prob * npix
      - searched_prob: cumulative probability enclosed at or above each pixel's density
      - reg90: boolean mask of the 90% credible region
      - area90_deg2: area of the 90% credible region in deg^2
    """
    with fits.open(path) as hdus:
        hdr = hdus[1].header
        assert hdr["PIXTYPE"] == "HEALPIX" and hdr["COORDSYS"] == "C"
        nside = int(hdr["NSIDE"])
        prob = hdus[1].data["PROBABILITY"].ravel().astype(float)
        if hdr["ORDERING"] == "RING":
            prob = hp.reorder(prob, r2n=True)
        else:
            assert hdr["ORDERING"] == "NESTED"
    prob = np.maximum(prob, 0.0)
    prob /= prob.sum()
    npix = prob.size
    density = prob * npix  # mean = 1 across the sky

    idx = np.argsort(prob)[::-1]
    csum = np.cumsum(prob[idx])
    searched_prob = np.empty_like(prob)
    searched_prob[idx] = csum

    cutoff = prob[idx[np.searchsorted(csum, 0.90)]]
    reg90 = prob >= cutoff
    area90_deg2 = float(reg90.mean() * FULL_SKY_DEG2)
    return {
        "nside": nside,
        "prob": prob,
        "density": density,
        "searched_prob": searched_prob,
        "reg90": reg90,
        "area90_deg2": area90_deg2,
    }


def compute_pair_sky_products(map1: Dict[str, np.ndarray], map2: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Compute overlap 90% CR, B_sky, and joint lensed-hypothesis sky posterior."""
    assert map1["nside"] == map2["nside"]
    nside = map1["nside"]
    d1, d2 = map1["density"], map2["density"]
    p1, p2 = map1["prob"], map2["prob"]

    B_sky = float(np.mean(d1 * d2))
    overlap90 = map1["reg90"] & map2["reg90"]
    overlap90_deg2 = float(overlap90.mean() * FULL_SKY_DEG2)

    # Joint sky posterior under H_L: p_joint(Omega) propto p1(Omega) * p2(Omega)
    p_joint = p1 * p2
    p_joint_sum = p_joint.sum()
    if p_joint_sum > 0:
        p_joint /= p_joint_sum
    density_joint = p_joint * p_joint.size  # equals (d1 * d2) / B_sky

    idx_j = np.argsort(p_joint)[::-1]
    csum_j = np.cumsum(p_joint[idx_j])
    searched_prob_joint = np.empty_like(p_joint)
    searched_prob_joint[idx_j] = csum_j
    cut_j = p_joint[idx_j[np.searchsorted(csum_j, 0.90)]]
    reg90_joint = p_joint >= cut_j
    joint90_deg2 = float(reg90_joint.mean() * FULL_SKY_DEG2)

    return {
        "nside": nside,
        "B_sky": B_sky,
        "overlap90": overlap90,
        "overlap90_deg2": overlap90_deg2,
        "p_joint": p_joint,
        "density_joint": density_joint,
        "searched_prob_joint": searched_prob_joint,
        "reg90_joint": reg90_joint,
        "joint90_deg2": joint90_deg2,
    }


def _schechter_vdf_unnorm(sigma: np.ndarray) -> np.ndarray:
    x = np.asarray(sigma, dtype=float) / VDF_SIGMA_STAR
    return (x ** VDF_ALPHA) * np.exp(-(x ** VDF_BETA)) * (VDF_BETA / np.asarray(sigma, dtype=float))


_VDF_NORM, _ = quad(_schechter_vdf_unnorm, VDF_SIGMA_MIN, VDF_SIGMA_MAX)


def field_vdf_pdf(sigma: np.ndarray) -> np.ndarray:
    """Normalized field early-type galaxy velocity dispersion PDF on [60, 600] km/s."""
    s = np.atleast_1d(np.asarray(sigma, dtype=float))
    out = np.zeros_like(s)
    mask = (s >= VDF_SIGMA_MIN) & (s <= VDF_SIGMA_MAX)
    out[mask] = _schechter_vdf_unnorm(s[mask]) / _VDF_NORM
    return out


class LerLensPriorKDE:
    """
    KDE priors from `ler` detectable lensed and unlensed short-GRB populations,
    paired with the empirical `lenscat` galaxy-lens redshift background.
    """

    def __init__(
        self,
        lensed_json: Path,
        unlensed_json: Path,
        bw_scale: float = 1.25,
    ):
        with open(lensed_json) as f:
            sim_l = json.load(f)
        with open(unlensed_json) as f:
            sim_u = json.load(f)

        # Extract exactly-2-detected-image pairs (matching paper's OLU framework)
        pdet = np.asarray(sim_l["pdet_net"]) == 1
        n_det = pdet.sum(axis=1)
        two = n_det == 2
        mask = pdet[two]

        times = np.asarray(sim_l["time_delays"], float)[two][mask].reshape(-1, 2)
        mu = np.asarray(sim_l["magnifications"], float)[two][mask].reshape(-1, 2)
        order = np.argsort(times, axis=1)
        times = np.take_along_axis(times, order, axis=1)
        mu = np.take_along_axis(mu, order, axis=1)

        self.dt_days = (times[:, 1] - times[:, 0]) / 86400.0
        self.mu_ratio = np.abs(mu[:, 1] / mu[:, 0])
        self.zl = np.asarray(sim_l["zl"], float)[two]
        self.zs = np.asarray(sim_l["zs"], float)[two]
        self.sigma = np.asarray(sim_l["sigma"], float)[two]

        # SIS Einstein radius in arcsec
        D_ls = LER_COSMOLOGY.angular_diameter_distance_z1z2(self.zl, self.zs).value
        D_s = LER_COSMOLOGY.angular_diameter_distance(self.zs).value
        self.theta_E = 4.0 * np.pi * (self.sigma / C_KM_S) ** 2 * (D_ls / D_s) * RAD_TO_ARCSEC

        # Unlensed detectable short-GRB source redshifts
        self.zs_unlensed = np.asarray(sim_u["zs"], float)

        # Keep strictly positive finite entries
        ok = (
            np.isfinite(self.dt_days) & (self.dt_days > 0)
            & np.isfinite(self.mu_ratio) & (self.mu_ratio > 0)
            & np.isfinite(self.zl) & (self.zl > 0)
            & np.isfinite(self.zs) & (self.zs > self.zl)
            & np.isfinite(self.sigma) & (self.sigma > 0)
            & np.isfinite(self.theta_E) & (self.theta_E > 0)
        )
        self.dt_days = self.dt_days[ok]
        self.mu_ratio = self.mu_ratio[ok]
        self.zl = self.zl[ok]
        self.zs = self.zs[ok]
        self.sigma = self.sigma[ok]
        self.theta_E = self.theta_E[ok]

        # Log-space arrays for smooth, strictly positive-support KDEs
        self.log_dt = np.log(self.dt_days)
        self.log_zl = np.log(self.zl)
        self.log_zs = np.log(self.zs)
        self.log_sigma = np.log(self.sigma)
        self.log_theta_E = np.log(self.theta_E)
        self.log_zs_u = np.log(self.zs_unlensed[self.zs_unlensed > 0])

        bw = lambda k: bw_scale * k.scotts_factor()

        # 1D marginal KDEs
        self.kde_log_dt = gaussian_kde(self.log_dt, bw_method=bw)
        self.kde_log_zl = gaussian_kde(self.log_zl, bw_method=bw)
        self.kde_log_zs = gaussian_kde(self.log_zs, bw_method=bw)
        self.kde_log_sigma = gaussian_kde(self.log_sigma, bw_method=bw)
        self.kde_log_theta_E = gaussian_kde(self.log_theta_E, bw_method=bw)
        self.kde_log_zs_u = gaussian_kde(self.log_zs_u, bw_method=bw)

        # 2D joint KDEs with log(dt) for exact conditioning p(x | dt) = p(x, dt) / p(dt)
        self.kde_zl_dt = gaussian_kde(np.vstack([self.log_zl, self.log_dt]), bw_method=bw)
        self.kde_sigma_dt = gaussian_kde(np.vstack([self.log_sigma, self.log_dt]), bw_method=bw)
        self.kde_thetaE_dt = gaussian_kde(np.vstack([self.log_theta_E, self.log_dt]), bw_method=bw)
        self.kde_zs_dt = gaussian_kde(np.vstack([self.log_zs, self.log_dt]), bw_method=bw)

        # 3D joint KDE for (zl, sigma, dt) and (zl, zs, dt)
        self.kde_zl_sigma_dt = gaussian_kde(
            np.vstack([self.log_zl, self.log_sigma, self.log_dt]), bw_method=bw
        )
        self.kde_zl_zs_dt = gaussian_kde(
            np.vstack([self.log_zl, self.log_zs, self.log_dt]), bw_method=bw
        )

        # Empirical background redshift KDE from lenscat galaxy lenses
        cat = lenscat.catalog
        gal_cat = cat[cat["type"] == "galaxy"]
        zl_cat = np.array([parse_zlens(x) for x in gal_cat["zlens"]], dtype=float)
        self.zl_lenscat_galaxy = zl_cat[np.isfinite(zl_cat) & (zl_cat > 0.01) & (zl_cat < 3.5)]
        self.kde_log_zl_cat = gaussian_kde(np.log(self.zl_lenscat_galaxy), bw_method=bw)

    # --- Marginal & conditional PDFs in physical units (with 1/x Jacobian) ---

    def _cond_pdf_1d(self, kde_2d: gaussian_kde, x: np.ndarray, dt_days: float) -> np.ndarray:
        """Evaluate p(x | dt_days) = p(log x, log dt) / (x * p_2d_marginal(log dt))."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros_like(x_arr)
        pos = np.isfinite(x_arr) & (x_arr > 0)
        if not np.any(pos):
            return out
        lx = np.log(x_arr[pos])
        ldt = np.full_like(lx, math.log(dt_days))
        # Exact marginal of kde_2d along axis 1 (log_dt) uses kde_2d's own bandwidth
        var_dt = float(kde_2d.covariance[1, 1])
        diff = math.log(dt_days) - kde_2d.dataset[1, :]
        p_ldt = float(np.mean(np.exp(-0.5 * diff * diff / var_dt)) / math.sqrt(2.0 * math.pi * var_dt))
        p_joint = kde_2d(np.vstack([lx, ldt]))
        out[pos] = p_joint / (x_arr[pos] * p_ldt)
        return out

    def pdf_zl_lensed(self, zl: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        if dt_days is None:
            z = np.atleast_1d(np.asarray(zl, dtype=float))
            out = np.zeros_like(z)
            m = np.isfinite(z) & (z > 0)
            out[m] = self.kde_log_zl(np.log(z[m])) / z[m]
            return out
        return self._cond_pdf_1d(self.kde_zl_dt, zl, dt_days)

    def pdf_zl_lenscat_bg(self, zl: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(zl, dtype=float))
        out = np.zeros_like(z)
        m = np.isfinite(z) & (z > 0)
        out[m] = self.kde_log_zl_cat(np.log(z[m])) / z[m]
        return out

    def pdf_sigma_lensed(self, sigma: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        if dt_days is None:
            s = np.atleast_1d(np.asarray(sigma, dtype=float))
            out = np.zeros_like(s)
            m = np.isfinite(s) & (s > 0)
            out[m] = self.kde_log_sigma(np.log(s[m])) / s[m]
            return out
        return self._cond_pdf_1d(self.kde_sigma_dt, sigma, dt_days)

    def pdf_thetaE_lensed(self, theta_E: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        if dt_days is None:
            t = np.atleast_1d(np.asarray(theta_E, dtype=float))
            out = np.zeros_like(t)
            m = np.isfinite(t) & (t > 0)
            out[m] = self.kde_log_theta_E(np.log(t[m])) / t[m]
            return out
        return self._cond_pdf_1d(self.kde_thetaE_dt, theta_E, dt_days)

    def pdf_zs_lensed(self, zs: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        if dt_days is None:
            z = np.atleast_1d(np.asarray(zs, dtype=float))
            out = np.zeros_like(z)
            m = np.isfinite(z) & (z > 0)
            out[m] = self.kde_log_zs(np.log(z[m])) / z[m]
            return out
        return self._cond_pdf_1d(self.kde_zs_dt, zs, dt_days)

    def pdf_zs_unlensed(self, zs: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(zs, dtype=float))
        out = np.zeros_like(z)
        m = np.isfinite(z) & (z > 0)
        out[m] = self.kde_log_zs_u(np.log(z[m])) / z[m]
        return out

    # --- Component Bayes factors ---

    def B_zl(self, zl: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        """
        Lens-redshift Bayes factor: p_ler(zl | dt, H_L) / p_lenscat(zl).

        - Missing / non-numeric zlens -> 1.0 (marginalized).
        - Unphysical ultra-low zlens (< 0.02, below ler detectable support) -> 0.0
          to avoid numerical 0/0 tail artifacts in log-KDE extrapolation.
        """
        z = np.atleast_1d(np.asarray(zl, dtype=float))
        out = np.ones_like(z)
        has_z = np.isfinite(z) & (z > 0)
        too_low = has_z & (z < 0.02)
        out[too_low] = 0.0
        in_support = has_z & (z >= 0.02) & (z <= 3.5)
        if np.any(in_support):
            num = self.pdf_zl_lensed(z[in_support], dt_days=dt_days)
            den = self.pdf_zl_lenscat_bg(z[in_support])
            # Guard against extreme upper-tail denominator underflow
            ratio = np.where(den > 1e-12, num / den, 0.0)
            out[in_support] = ratio
        too_high = has_z & (z > 3.5)
        out[too_high] = 0.0
        return out

    def B_sigma_vs_field(self, sigma: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        """Lens velocity-dispersion BF vs field early-type galaxies."""
        s = np.atleast_1d(np.asarray(sigma, dtype=float))
        num = self.pdf_sigma_lensed(s, dt_days=dt_days)
        den = field_vdf_pdf(s)
        out = np.ones_like(s)
        valid = np.isfinite(s) & (s > 0) & (den > 0)
        out[valid] = num[valid] / den[valid]
        return out

    def B_sigma_vs_lenscat(self, sigma: np.ndarray, dt_days: float) -> np.ndarray:
        """Velocity-dispersion BF vs an unrelated strong-lensing galaxy (delay-matching gain)."""
        s = np.atleast_1d(np.asarray(sigma, dtype=float))
        num = self.pdf_sigma_lensed(s, dt_days=dt_days)
        den = self.pdf_sigma_lensed(s, dt_days=None)
        out = np.ones_like(s)
        valid = np.isfinite(s) & (s > 0) & (den > 0)
        out[valid] = num[valid] / den[valid]
        return out

    def B_thetaE_vs_lenscat(self, theta_E: np.ndarray, dt_days: float) -> np.ndarray:
        """Einstein-radius BF vs an unrelated strong-lensing galaxy (delay-matching gain)."""
        t = np.atleast_1d(np.asarray(theta_E, dtype=float))
        num = self.pdf_thetaE_lensed(t, dt_days=dt_days)
        den = self.pdf_thetaE_lensed(t, dt_days=None)
        out = np.ones_like(t)
        valid = np.isfinite(t) & (t > 0) & (den > 0)
        out[valid] = num[valid] / den[valid]
        return out

    def B_zs_host(self, zs: np.ndarray, dt_days: Optional[float] = None) -> np.ndarray:
        """Host-galaxy redshift Bayes factor: p_ler(zs | dt, H_L) / p_ler(zs | H_U)."""
        z = np.atleast_1d(np.asarray(zs, dtype=float))
        num = self.pdf_zs_lensed(z, dt_days=dt_days)
        den = self.pdf_zs_unlensed(z)
        out = np.ones_like(z)
        valid = np.isfinite(z) & (z > 0) & (den > 0)
        out[valid] = num[valid] / den[valid]
        return out


def flag_angular_duplicates(ra_deg: np.ndarray, dec_deg: np.ndarray, tol_arcsec: float = 30.0) -> np.ndarray:
    """
    Flag near-duplicate catalog entries within `tol_arcsec` on the sky.
    Returns boolean array where True marks a secondary duplicate of an earlier row.
    """
    n = len(ra_deg)
    is_dup = np.zeros(n, dtype=bool)
    if n <= 1:
        return is_dup
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    cos_tol = math.cos(math.radians(tol_arcsec / 3600.0))
    for i in range(n):
        if is_dup[i]:
            continue
        dots = x[i] * x[i + 1 :] + y[i] * y[i + 1 :] + z[i] * z[i + 1 :]
        matches = np.where(dots >= cos_tol)[0]
        if matches.size > 0:
            is_dup[i + 1 + matches] = True
    return is_dup


def crossmatch_lenscat_pair(
    map1: Dict[str, np.ndarray],
    map2: Dict[str, np.ndarray],
    pair_sky: Dict[str, object],
    prior_kde: LerLensPriorKDE,
    dt_days: float,
    region: str = "overlap90",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Crossmatch `lenscat` against a GRB pair's sky localization and compute
    per-lens and catalog-marginalized association Bayes factors.

    Parameters
    ----------
    region : {'overlap90', 'joint90'}
        Which 90% region to select candidate lenses from.
    """
    cat = lenscat.catalog
    ra = np.asarray(cat["RA"], dtype=float)
    dec = np.asarray(cat["DEC"], dtype=float)
    nside = int(pair_sky["nside"])
    pix = hp.ang2pix(nside, np.deg2rad(90.0 - dec), np.deg2rad(ra), nest=True)

    # Full-catalog sky & redshift factors (needed for exact catalog-marginalized B_lens^cat)
    B_sky_pair = float(pair_sky["B_sky"])
    d1_all = map1["density"][pix]
    d2_all = map2["density"][pix]
    B_sky_given_L_all = pair_sky["density_joint"][pix]  # (d1 * d2) / B_sky
    B_sky_12_all = d1_all * d2_all

    zl_all = np.array([parse_zlens(x) for x in cat["zlens"]], dtype=float)
    B_zl_all = prior_kde.B_zl(zl_all, dt_days=dt_days)
    # Note: for lenses without numeric zlens, B_zl = 1.0 (marginalized over zl)
    B_assoc_all = B_sky_given_L_all * B_zl_all

    # Catalog-marginalized averages over galaxy lenses in the full catalog
    is_gal = np.asarray(cat["type"]) == "galaxy"
    is_conf_gal = is_gal & (np.asarray(cat["grading"]) == "confident")
    B_bar_all_gal = float(np.mean(B_assoc_all[is_gal]))
    B_bar_conf_gal = float(np.mean(B_assoc_all[is_conf_gal]))
    B_bar_all_cat = float(np.mean(B_assoc_all))

    # Region mask
    if region == "overlap90":
        reg_mask = pair_sky["overlap90"][pix]
    elif region == "joint90":
        reg_mask = pair_sky["reg90_joint"][pix]
    else:
        raise ValueError(f"Unknown region: {region}")

    idx = np.where(reg_mask)[0]
    df = pd.DataFrame(
        {
            "name": [str(cat["name"][i]) for i in idx],
            "RA_deg": ra[idx],
            "DEC_deg": dec[idx],
            "type": [str(cat["type"][i]) for i in idx],
            "grading": [str(cat["grading"][i]) for i in idx],
            "zlens_raw": [str(cat["zlens"][i]) for i in idx],
            "zlens": zl_all[idx],
            "in_overlap90": pair_sky["overlap90"][pix[idx]],
            "in_joint90": pair_sky["reg90_joint"][pix[idx]],
            "searched_prob_1": map1["searched_prob"][pix[idx]],
            "searched_prob_2": map2["searched_prob"][pix[idx]],
            "searched_prob_joint": pair_sky["searched_prob_joint"][pix[idx]],
            "B_sky_12": B_sky_12_all[idx],
            "B_sky_given_L": B_sky_given_L_all[idx],
            "B_zl": B_zl_all[idx],
            "B_assoc_lens": B_assoc_all[idx],
            "ref": [str(cat["ref"][i]) for i in idx],
        }
    )

    # Sort descending by association Bayes factor
    df = df.sort_values("B_assoc_lens", ascending=False).reset_index(drop=True)
    df["is_near_dup_30arcsec"] = flag_angular_duplicates(
        df["RA_deg"].to_numpy(), df["DEC_deg"].to_numpy(), tol_arcsec=30.0
    )

    # Conditional posterior weight among matched galaxy lenses in this region (given lens is in region)
    gal_sum = df.loc[df["type"] == "galaxy", "B_assoc_lens"].sum()
    df["P_given_gal_in_region"] = np.where(
        (df["type"] == "galaxy") & (gal_sum > 0), df["B_assoc_lens"] / gal_sum, 0.0
    )
    # Full-catalog conditional posterior weight (given true lens is in lenscat galaxy catalog)
    full_gal_sum = float(np.sum(B_assoc_all[is_gal]))
    df["P_given_in_lenscat_gal"] = np.where(
        (df["type"] == "galaxy") & (full_gal_sum > 0), df["B_assoc_lens"] / full_gal_sum, 0.0
    )

    # Local footprint density check: average B_assoc among galaxy lenses inside this region
    gal_in_reg = df[df["type"] == "galaxy"]
    mean_B_local = float(gal_in_reg["B_assoc_lens"].mean()) if len(gal_in_reg) > 0 else 0.0

    # Catalog-marginalized incremental Bayes factors B_lens^cat = (1 - f) + f * B_bar
    cat_stats = {
        "n_total": int(len(df)),
        "n_unique_30arcsec": int((~df["is_near_dup_30arcsec"]).sum()),
        "n_galaxy": int((df["type"] == "galaxy").sum()),
        "n_cluster": int((df["type"] == "cluster").sum()),
        "n_group": int((df["type"] == "group").sum()),
        "n_confident_all": int((df["grading"] == "confident").sum()),
        "n_confident_galaxy": int(((df["type"] == "galaxy") & (df["grading"] == "confident")).sum()),
        "n_with_zlens": int(df["zlens"].notna().sum()),
        "n_galaxy_with_zlens": int(((df["type"] == "galaxy") & df["zlens"].notna()).sum()),
        "max_B_sky_given_L_gal": float(gal_in_reg["B_sky_given_L"].max()) if len(gal_in_reg) else np.nan,
        "max_B_zl_gal": float(gal_in_reg["B_zl"].max()) if len(gal_in_reg) else np.nan,
        "max_B_assoc_gal": float(gal_in_reg["B_assoc_lens"].max()) if len(gal_in_reg) else np.nan,
        "mean_B_assoc_local_gal": mean_B_local,
        "B_bar_all_lenscat_gal": B_bar_all_gal,
        "B_bar_conf_lenscat_gal": B_bar_conf_gal,
        "B_bar_all_lenscat": B_bar_all_cat,
        "B_lens_cat_f0p001": 0.999 + 0.001 * B_bar_all_gal,
        "B_lens_cat_f0p01": 0.99 + 0.01 * B_bar_all_gal,
        "B_lens_cat_f0p1": 0.9 + 0.1 * B_bar_all_gal,
        "B_lens_cat_f1p0": B_bar_all_gal,
    }
    return df, cat_stats
