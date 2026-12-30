"""
Cluster-lensing time-delay and magnification-ratio distributions from recent
literature, and recomputation of single-trigger short-GRB lensing Bayes factors
(B_U^L) and posterior odds (O_U^L) across all 61 screened Fermi/GBM pairs.

Literature sources incorporated:
  1. Shan, Wang, Mao, Yang & Zumalacarregui (2026), arXiv:2609.16891
     - Composite clusters (1e14 - 1.6e15 Msun): eNFW + BCG + ICL + subhalos + satellites.
     - Full sample: median dt = 76 d, peak ~ 110 d; broadened magnification ratio.
     - Detected (rho > 8): median dt = 15.4 d, 9.1% > 365 d, 3.3% > 1000 d;
       magnification-ratio distribution similar to galaxy-scale lenses.
  2. Li, Liao, Sun, Yang, Ding, Biesiada & Liu (2026), ApJS 284, 56, arXiv:2603.09289
     - GW-LMC public mock catalog (SL-Hammocks composite halo model: galaxies, groups,
       clusters, subhalos, shear). Directly filtered to M_halo >= 1e14 Msun (Cluster)
       and M_halo >= 1e13 Msun (Group+Cluster), then weighted by exact z-marginalized
       Fermi/GBM short-GRB two-image detectability P_det,2(mu_min) using the
       Pracchia & Salafia (2026) power-law QUSJ short-GRB population.
  3. Vujeva, Ezquiaga, Lo & Chan (2025), PRD 112, 063044, arXiv:2501.02096
     - Realistic HST+MUSE LENSTOOL cluster models (Abell 2390, Abell 370, El Gordo,
       M ~ 1e15 Msun): detected pairs span ~1e-2 to ~10 yr (median ~ 180 d),
       relative magnification mu_r in [1, 5] concentrated in [1, 2.5].
  4. Smith, Robertson et al. (2023), MNRAS 520, 702, arXiv:2204.12977
     - Analytic cluster pseudo-caustic & fold-caustic time-delay scaling laws
       calibrated to 79 observed clusters (theta_E=10", kappa_E=0.8, eta_E=0.5).
  5. Chen, Xie, Lu et al. (2024), ApJ 977, 64, arXiv:2410.20701
     - CosmoDC2 cluster/group optical depths: 1e13-1e15 Msun rate ~ comparable to
       galaxies; pure clusters (1e14-1e15 Msun) ~ 10-20% of total lensing rate.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.special import expit, logsumexp, ndtr
from scipy.stats import gaussian_kde, norm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LER_DIR = REPO / "data" / "ler_data"
SHORT_DIR = REPO / "short_grb_node_analysis"
GWLMC_DIR = HERE / "gw_lmc_data"

sys.path.insert(0, str(REPO / "data"))
from grb_pdet import GRB
from grb_redshift import GRBRedshift

T_1YR_DAYS = 365.25             # Exact paper baseline (audit_odds.py / short_grb_lib.py)
T_10YR_DAYS = 10.0 * 365.25     # Full-mission 10-year baseline for multi-year cluster delays
R_MIN, R_MAX = 0.05, 5.0
Y_GRID = np.linspace(np.log(R_MIN), np.log(R_MAX), 401)


def log_cell(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    return np.log(0.5 * (np.r_[0.0, d] + np.r_[d, 0.0]))


# ---------------------------------------------------------------------------
# 1. Model abstractions: bivariate (ln dt, ln r) densities
# ---------------------------------------------------------------------------

class BivariateLognormalModel:
    """Bivariate normal in (x = ln(dt/day), y = ln r)."""

    def __init__(self, name: str, label: str, reference: str,
                 mu_x: float, sig_x: float, mu_y: float, sig_y: float, rho: float,
                 rate_ratio_vs_gal: float):
        self.name = name
        self.label = label
        self.reference = reference
        self.mu_x, self.sig_x = float(mu_x), float(sig_x)
        self.mu_y, self.sig_y = float(mu_y), float(sig_y)
        self.rho = float(rho)
        self.rate_ratio_vs_gal = float(rate_ratio_vs_gal)

    def f_dt(self, dt_days: np.ndarray | float) -> np.ndarray:
        dt = np.asarray(dt_days, dtype=float)
        return norm.pdf(np.log(dt), loc=self.mu_x, scale=self.sig_x) / dt

    def survey_integrals(self, T_days: float) -> tuple[float, float]:
        """Exact analytic I_U(T) and I_L(T) = int_0^T (T - t) f_L(t) dt."""
        I_U = 0.5 * T_days**2
        z = (np.log(T_days) - self.mu_x) / self.sig_x
        I_L = float(
            T_days * ndtr(z)
            - np.exp(self.mu_x + 0.5 * self.sig_x**2) * ndtr(z - self.sig_x)
        )
        return I_U, I_L

    def cond_y_pdf(self, dt_day: float, y: np.ndarray) -> np.ndarray:
        """Conditional density p(y = ln r | dt_day), normalized on [ln R_MIN, ln R_MAX]."""
        x = np.log(dt_day)
        m_cond = self.mu_y + self.rho * (self.sig_y / self.sig_x) * (x - self.mu_x)
        s_cond = self.sig_y * np.sqrt(max(1.0 - self.rho**2, 1e-6))
        lp = norm.logpdf(y, loc=m_cond, scale=s_cond)
        logZ = logsumexp(lp + log_cell(y))
        return np.exp(lp - logZ)

    def marginal_y_pdf(self, y: np.ndarray) -> np.ndarray:
        return norm.pdf(y, loc=self.mu_y, scale=self.sig_y)

    def summary_stats(self, window_b: float) -> dict:
        qs = [0.10, 0.25, 0.50, 0.75, 0.90]
        dt_q = np.exp(norm.ppf(qs, loc=self.mu_x, scale=self.sig_x))
        r_q = np.exp(norm.ppf(qs, loc=self.mu_y, scale=self.sig_y))
        p_le_win = float(norm.cdf(np.log(window_b), loc=self.mu_x, scale=self.sig_x))
        p_gt_365 = float(1.0 - norm.cdf(np.log(365.25), loc=self.mu_x, scale=self.sig_x))
        p_gt_1000 = float(1.0 - norm.cdf(np.log(1000.0), loc=self.mu_x, scale=self.sig_x))
        return dict(
            model=self.name, label=self.label, reference=self.reference,
            dt_q10=dt_q[0], dt_med=dt_q[2], dt_q90=dt_q[4],
            frac_le_screen=p_le_win, frac_gt_365d=p_gt_365, frac_gt_1000d=p_gt_1000,
            r_q10=r_q[0], r_med=r_q[2], r_q90=r_q[4],
            corr_ln=self.rho, rate_ratio_vs_gal=self.rate_ratio_vs_gal,
        )


class BivariateKDEModel:
    """Weighted bivariate Gaussian KDE in (x = ln(dt/day), y = ln r), matching
    short_grb_lib.py / audit_odds.py exactly."""

    def __init__(self, name: str, label: str, reference: str,
                 dt_days: np.ndarray, r: np.ndarray, weights: np.ndarray | None,
                 bw_mult: float, rate_ratio_vs_gal: float):
        self.name = name
        self.label = label
        self.reference = reference
        self.rate_ratio_vs_gal = float(rate_ratio_vs_gal)
        self.dt_samples = np.asarray(dt_days, dtype=float)
        self.r_samples = np.asarray(r, dtype=float)
        if weights is None:
            self.weights = np.ones(len(self.dt_samples), dtype=float)
        else:
            self.weights = np.asarray(weights, dtype=float)
        self.weights = self.weights / self.weights.sum()
        self.x = np.log(self.dt_samples)
        self.y = np.log(self.r_samples)
        self.kde_joint = gaussian_kde(
            np.vstack([self.x, self.y]),
            weights=self.weights,
            bw_method=lambda k: bw_mult * k.scotts_factor(),
        )
        self.kde_x = gaussian_kde(self.x, weights=self.weights, bw_method=self.kde_joint.factor)
        self.kde_y = gaussian_kde(self.y, weights=self.weights, bw_method=self.kde_joint.factor)
        # Exact 1D Gaussian kernel standard deviation in x = ln(dt/day)
        self.s_x = float(np.sqrt(self.kde_x.covariance[0, 0]))

    def f_dt(self, dt_days: np.ndarray | float) -> np.ndarray:
        dt = np.asarray(dt_days, dtype=float)
        return self.kde_x.evaluate(np.log(dt)) / dt

    def survey_integrals(self, T_days: float) -> tuple[float, float]:
        """Exact analytic mixture integral of each lognormal KDE kernel over [0, T],
        matching audit_odds.py to machine precision."""
        I_U = 0.5 * T_days**2
        z = (np.log(T_days) - self.x) / self.s_x
        kern_il = T_days * ndtr(z) - np.exp(self.x + 0.5 * self.s_x**2) * ndtr(z - self.s_x)
        I_L = float(np.sum(self.weights * kern_il))
        return I_U, I_L

    def cond_y_pdf(self, dt_day: float, y: np.ndarray) -> np.ndarray:
        pts = np.vstack([np.full_like(y, np.log(dt_day)), y])
        lp = self.kde_joint.logpdf(pts)
        logZ = logsumexp(lp + log_cell(y))
        return np.exp(lp - logZ)

    def marginal_y_pdf(self, y: np.ndarray) -> np.ndarray:
        return self.kde_y.evaluate(y)

    def summary_stats(self, window_b: float) -> dict:
        def wq(vals, qs):
            idx = np.argsort(vals)
            cdf = np.cumsum(self.weights[idx])
            return np.interp(qs, cdf, vals[idx])
        dt_q = wq(self.dt_samples, [0.10, 0.25, 0.50, 0.75, 0.90])
        r_q = wq(self.r_samples, [0.10, 0.25, 0.50, 0.75, 0.90])
        mx = np.sum(self.weights * self.x)
        my = np.sum(self.weights * self.y)
        vx = np.sum(self.weights * (self.x - mx)**2)
        vy = np.sum(self.weights * (self.y - my)**2)
        corr = float(np.sum(self.weights * (self.x - mx) * (self.y - my)) / np.sqrt(vx * vy))
        return dict(
            model=self.name, label=self.label, reference=self.reference,
            dt_q10=dt_q[0], dt_med=dt_q[2], dt_q90=dt_q[4],
            frac_le_screen=float(np.sum(self.weights[self.dt_samples <= window_b])),
            frac_gt_365d=float(np.sum(self.weights[self.dt_samples > 365.25])),
            frac_gt_1000d=float(np.sum(self.weights[self.dt_samples > 1000.0])),
            r_q10=r_q[0], r_med=r_q[2], r_q90=r_q[4],
            corr_ln=corr, rate_ratio_vs_gal=self.rate_ratio_vs_gal,
        )


# ---------------------------------------------------------------------------
# 2. Load exact Galaxy LeR baseline (60-600 km/s) + GW-LMC with GRB selection
# ---------------------------------------------------------------------------

def load_galaxy_ler():
    """Load the exact galaxy-scale EPL+shear LeR baseline used in paper/main.tex
    (sigma in [60, 600] km/s, Pracchia & Salafia 2026 power-law short-GRB model)."""
    def read(name):
        return json.loads((LER_DIR / name).read_text())
    ru = float(read("meta_unlensed_powerlaw.json")["total_rate"][-1])
    rl = float(read("meta_lensed_powerlaw_60_600sigma.json")["total_rate"][-1])
    sim = read("n_lensed_param_detectable_powerlaw_60_600sigma.json")
    det = np.asarray(sim["pdet_net"]) == 1
    two = det.sum(axis=1) == 2
    rl2 = rl * (two.sum() / (det.sum(axis=1) >= 2).sum())
    times = np.asarray(sim["time_delays"], float)[two][det[two]].reshape(-1, 2)
    mu = np.abs(np.asarray(sim["magnifications"], float))[two][det[two]].reshape(-1, 2)
    order = np.argsort(times, axis=1)
    times = np.take_along_axis(times, order, 1)
    mu = np.take_along_axis(mu, order, 1)
    dt_days = (times[:, 1] - times[:, 0]) / 86400.0
    r = mu[:, 1] / mu[:, 0]
    screen_dt_max = 61.664803  # 90th-percentile delay cut used to select the 61 pairs
    model = BivariateKDEModel(
        name="Galaxy_LeR",
        label=r"Galaxy EPL+shear ($\sigma\in[60,600]$ km/s, LeR)",
        reference="This work / Pracchia & Salafia (2026)",
        dt_days=dt_days, r=r, weights=None, bw_mult=2.0, rate_ratio_vs_gal=1.0,
    )
    return model, dict(R_U=ru, R_L=rl, R_L2=rl2, screen_dt_max=screen_dt_max)


def build_grb_marginal_pdet_mu():
    """Exact Fermi/GBM 2-image detection probability marginalized over the
    strong-lensing-weighted short-GRB source redshift distribution p_GRB(z)*d_c(z)^3,
    using stratified log-angle viewing-angle importance sampling for smooth accuracy
    down to P_det ~ 1e-10."""
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    grb = GRB(analysis="pracchia2026", dtd_model="power_law", seed=42)
    grbz = GRBRedshift(dtd_model="power_law")

    rng = np.random.default_rng(12345)
    N = 150_000
    u_lo, u_hi = np.log(1e-4), np.log(np.pi / 2.0)
    u = rng.uniform(u_lo, u_hi, N)
    tv = np.exp(u)
    w_tv = np.sin(tv) * tv * (u_hi - u_lo) / N
    Lc = grb.sample_L_c(N)
    Epc = grb.sample_Ep_c(Lc)
    L = grb.luminosity(tv, Lc)
    Ep = grb.spectral_peak_energy(tv, Epc)

    lmu_grid = np.linspace(-1.5, 3.0, 200)
    mu_grid = 10.0**lmu_grid
    z_grid = np.linspace(0.1, 6.0, 48)
    w_z = np.array([
        float(np.atleast_1d(grbz.pdf(z))[0]) * (cosmo.comoving_distance(z).value / 1000.0)**3
        for z in z_grid
    ])
    w_z /= w_z.sum()

    pbar = np.zeros_like(lmu_grid)
    for z, wz in zip(z_grid, w_z):
        dL = cosmo.luminosity_distance(z).value
        F0 = grb.photon_flux(L, Ep, z, dL)
        Ep_obs = Ep / (1.0 + z)
        ok = (Ep_obs > grb.Ep_min) & (Ep_obs < grb.Ep_max)
        if not np.any(ok):
            continue
        F_ok = F0[ok]
        w_ok = w_tv[ok]
        idx = np.argsort(F_ok)
        F_s = F_ok[idx]
        w_tail = np.cumsum(w_ok[idx][::-1])[::-1]
        thr = grb.p_lim / mu_grid
        pos = np.searchsorted(F_s, thr)
        p_z = np.where(pos < len(w_tail), w_tail[np.minimum(pos, len(w_tail) - 1)], 0.0)
        pbar += wz * (grb.f_sky**2) * p_z

    return lmu_grid, pbar


def load_gwlmc_grb_weighted():
    """Load Li et al. (2026) GW-LMC AnySNR1 simulated pairs (SL-Hammocks composite
    halo model) and apply exact z-marginalized Fermi/GBM short-GRB two-image
    detectability P_det,2(mu_min) to construct Group+Cluster (>=1e13 Msun) and
    Cluster (>=1e14 Msun) 2D (ln dt, ln r) KDEs."""
    lmu_grid, pbar_grid = build_grb_marginal_pdet_mu()

    base = GWLMC_DIR / "AnySNR1__BBH_ETCE_Any_Detected_SNR1_"
    lens = pd.read_csv(str(base) + "LensParams.csv")
    img = pd.read_csv(str(base) + "ImageParams.csv")
    src = pd.read_csv(str(base) + "SourceParams.csv")
    df = lens.merge(img, on="event_id").merge(src[["event_id", "z_source"]], on="event_id")

    rows = []
    for r in df.itertuples():
        mags = np.abs(ast.literal_eval(r.img_mags))
        delays = np.asarray(ast.literal_eval(r.img_delays_days), float)
        keep = mags > 0.05  # remove demagnified central image
        if keep.sum() < 2:
            continue
        d_k, m_k = delays[keep], mags[keep]
        order = np.argsort(d_k)
        d_k, m_k = d_k[order], m_k[order]
        n_pairs = len(d_k) * (len(d_k) - 1) // 2
        for i in range(len(d_k)):
            for j in range(i + 1, len(d_k)):
                dt = d_k[j] - d_k[i]
                if dt > 0:
                    mu_min = min(m_k[i], m_k[j])
                    w_det = float(np.interp(np.clip(np.log10(mu_min), -1.5, 3.0), lmu_grid, pbar_grid))
                    if w_det > 0:
                        rows.append((r.host_halo_mass, r.z_source, dt, m_k[j] / m_k[i], w_det / n_pairs))

    pairs = pd.DataFrame(rows, columns=["M_halo", "zs", "dt", "r", "w"])
    sub_gc = pairs[pairs.M_halo >= 1e13]
    sub_cl = pairs[pairs.M_halo >= 1e14]
    ess_gc = (sub_gc.w.sum()**2) / np.sum(sub_gc.w.values**2)
    ess_cl = (sub_cl.w.sum()**2) / np.sum(sub_cl.w.values**2)
    print(f"GW-LMC Group+Cluster (>=1e13 Msun): N_pairs={len(sub_gc)}, ESS={ess_gc:.1f}")
    print(f"GW-LMC Cluster (>=1e14 Msun):       N_pairs={len(sub_cl)}, ESS={ess_cl:.1f}")

    m_gc = BivariateKDEModel(
        name="GWLMC_GrpClust_GRB",
        label=r"GW-LMC Group+Cluster ($\geq 10^{13}\,M_\odot$, GBM-weighted)",
        reference="Li et al. (2026, arXiv:2603.09289) + GBM selection",
        dt_days=sub_gc.dt.values, r=sub_gc.r.values, weights=sub_gc.w.values,
        bw_mult=1.5, rate_ratio_vs_gal=0.80,
    )
    m_cl = BivariateKDEModel(
        name="GWLMC_Cluster_GRB",
        label=r"GW-LMC Cluster ($\geq 10^{14}\,M_\odot$, GBM-weighted)",
        reference="Li et al. (2026, arXiv:2603.09289) + GBM selection",
        dt_days=sub_cl.dt.values, r=sub_cl.r.values, weights=sub_cl.w.values,
        bw_mult=1.5, rate_ratio_vs_gal=0.20,
    )
    return m_gc, m_cl, pairs


def build_all_models():
    gal_model, ler_meta = load_galaxy_ler()
    gwlmc_gc, gwlmc_cl, _ = load_gwlmc_grb_weighted()

    # Shan et al. (2026, arXiv:2609.16891) detected cluster model:
    # median = 15.4 d, P(dt > 365 d) = 9.1%, P(dt > 1000 d) = 3.3% -> sigma_ln_dt = 2.372
    # Detected magnification ratio closely resembles galaxy-scale distribution.
    shan_det = BivariateLognormalModel(
        name="Shan2026_Cluster_Det",
        label=r"Shan+26 Cluster (detected, $10^{14}$–$10^{15.2}\,M_\odot$)",
        reference="Shan et al. (2026, arXiv:2609.16891)",
        mu_x=np.log(15.4), sig_x=2.372,
        mu_y=-0.138, sig_y=0.688, rho=-0.15,
        rate_ratio_vs_gal=0.20,
    )

    # Shan et al. (2026, arXiv:2609.16891) full unbiased cluster model:
    # median = 76 d, peak ~ 110 d; broadened magnification ratio due to satellites.
    shan_full = BivariateLognormalModel(
        name="Shan2026_Cluster_Full",
        label=r"Shan+26 Cluster (full unbiased, $10^{14}$–$10^{15.2}\,M_\odot$)",
        reference="Shan et al. (2026, arXiv:2609.16891)",
        mu_x=np.log(76.0), sig_x=2.15,
        mu_y=-0.138, sig_y=1.00, rho=-0.10,
        rate_ratio_vs_gal=0.20,
    )

    # Vujeva et al. (2025, PRD 112, 063044, arXiv:2501.02096) & Smith et al. (2023):
    # Massive substructured clusters (~1e15 Msun: Abell 2390, Abell 370, El Gordo)
    # Detected pairs span ~0.01 to 10 yr (median ~ 180 d, 10-90% ~ [26, 1230] d),
    # broadened relative magnification (mu_r in [1, 5], concentrated in [1, 2.5]).
    vujeva_cl = BivariateLognormalModel(
        name="Vujeva2025_MassiveCl",
        label=r"Vujeva+25 Massive Clusters ($\sim 10^{15}\,M_\odot$, LENSTOOL)",
        reference="Vujeva et al. (2025, arXiv:2501.02096); Smith+23",
        mu_x=np.log(180.0), sig_x=1.50,
        mu_y=0.0, sig_y=0.85, rho=0.0,
        rate_ratio_vs_gal=0.10,
    )

    models = [gal_model, shan_det, shan_full, gwlmc_gc, gwlmc_cl, vujeva_cl]
    return models, ler_meta


# ---------------------------------------------------------------------------
# 3. Prior-ratio reweighting for B_LC
# ---------------------------------------------------------------------------

def reweight_lc_bf(model, gal_model, delay_days: float, r_map: float,
                   sigma_y: float = 0.10) -> float:
    """Importance-ratio factor B_LC^(model) / B_LC^(galaxy) accounting for the
    change in conditional magnification-ratio prior p(ln r | dt) over [0.05, 5.0]."""
    p_gal = gal_model.cond_y_pdf(delay_days, Y_GRID)
    p_mod = model.cond_y_pdf(delay_days, Y_GRID)
    ratio_curve = np.divide(p_mod, np.maximum(p_gal, 1e-300))
    y0 = np.clip(np.log(r_map), Y_GRID[0], Y_GRID[-1])
    if sigma_y <= 0.0:
        return float(np.interp(y0, Y_GRID, ratio_curve))
    w = np.exp(-0.5 * ((Y_GRID - y0) / sigma_y)**2)
    w /= np.sum(w)
    return float(np.sum(w * ratio_curve))


# ---------------------------------------------------------------------------
# 4. Load verified 61 single-trigger short-GRB pairs
# ---------------------------------------------------------------------------

def load_short_grb_61():
    """Load verified 61 pairs + refined top-5 r_map and joint BLU_light."""
    ver = pd.read_csv(SHORT_DIR / "joint_odds_verified.csv", float_precision="round_trip")
    all61 = pd.read_csv(SHORT_DIR / "all_candidates_joint_results.csv", float_precision="round_trip")
    df = ver.merge(
        all61[["event", "earlier_grb", "later_grb", "dt_ms", "r_map_joint", "lnB_morph", "lnB_col"]],
        on="event", how="left", validate="one_to_one",
    )
    for path in sorted(SHORT_DIR.glob("top[1-5]_*_summary.json")):
        d = json.loads(path.read_text())
        mask = df["event"] == d["event"]
        df.loc[mask, "lnB_morph"] = d["lnB_morph"]
        df.loc[mask, "lnB_col"] = d["lnB_col"]
    return df


def main():
    models, ler_meta = build_all_models()
    gal_model = models[0]
    screen_b = ler_meta["screen_dt_max"]
    R_U, R_L2_gal = ler_meta["R_U"], ler_meta["R_L2"]
    rate_pref_gal_day = 365.25 * R_L2_gal / (R_U**2)

    df = load_short_grb_61()

    # Exact baseline verification against short_grb_node_analysis/joint_odds_verified.csv
    iu_1y, il_gal_1y = gal_model.survey_integrals(T_1YR_DAYS)
    b_time_check = gal_model.f_dt(df["time delay (days)"].values) * (iu_1y / il_gal_1y)
    prior_1y_gal = rate_pref_gal_day * (il_gal_1y / iu_1y)
    olu_check = prior_1y_gal * b_time_check * df["BLU sky"].values * df["BLU light"].values
    max_rel_bt = float(np.max(np.abs(b_time_check - df["BLU time"].values) / df["BLU time"].values))
    max_rel_olu = float(np.max(np.abs(olu_check - df["OLU time-sky-light"].values) / df["OLU time-sky-light"].values))
    print(f"Galaxy baseline verification vs joint_odds_verified.csv:")
    print(f"  max rel err (B_time, 1yr) = {max_rel_bt:.2e}")
    print(f"  max rel err (OLU_total)   = {max_rel_olu:.2e}")
    print(f"  Galaxy 1yr prior odds     = {prior_1y_gal:.6e}")
    assert max_rel_bt < 1e-9 and max_rel_olu < 1e-9, "Galaxy baseline mismatch!"

    # Export model summary table
    model_rows = []
    model_integrals = {}
    for m in models:
        st = m.summary_stats(screen_b)
        iu_1, il_1 = m.survey_integrals(T_1YR_DAYS)
        iu_10, il_10 = m.survey_integrals(T_10YR_DAYS)
        model_integrals[m.name] = dict(iu_1=iu_1, il_1=il_1, iu_10=iu_10, il_10=il_10)
        st["I_L_frac_1yr"] = il_1 / T_1YR_DAYS
        st["I_L_frac_10yr"] = il_10 / T_10YR_DAYS
        st["prior_odds_1yr"] = rate_pref_gal_day * m.rate_ratio_vs_gal * (il_1 / iu_1)
        st["prior_odds_10yr"] = rate_pref_gal_day * m.rate_ratio_vs_gal * (il_10 / iu_10)
        model_rows.append(st)

    summary_df = pd.DataFrame(model_rows)
    summary_df.to_csv(HERE / "cluster_models_summary.csv", index=False)
    print("\n=== Cluster vs. Galaxy Lensing Population Summary ===")
    cols_show = ["model", "dt_q10", "dt_med", "dt_q90", "frac_le_screen", "frac_gt_365d", "r_med", "r_q90", "corr_ln"]
    print(summary_df[cols_show].to_string(index=False))

    # Recompute BLU (1-yr & 10-yr) and window-independent OLU for all 61 pairs
    records = []
    for _, row in df.iterrows():
        dt = float(row["time delay (days)"])
        b_sky = float(row["BLU sky"])
        b_lc_gal = float(row["BLU light"])
        r_map = float(row["r_map_joint"])
        event_name = str(row["event"])
        f_gal = float(np.atleast_1d(gal_model.f_dt(dt))[0])

        for m in models:
            integ = model_integrals[m.name]
            f_m = float(np.atleast_1d(m.f_dt(dt))[0])
            b_time_1yr = f_m * (integ["iu_1"] / integ["il_1"])
            b_time_10yr = f_m * (integ["iu_10"] / integ["il_10"])
            lc_rw = 1.0 if m.name == "Galaxy_LeR" else reweight_lc_bf(m, gal_model, dt, r_map, sigma_y=0.10)
            lc_rw_point = 1.0 if m.name == "Galaxy_LeR" else reweight_lc_bf(m, gal_model, dt, r_map, sigma_y=0.0)
            b_lc = b_lc_gal * lc_rw

            blu_total_1yr = b_time_1yr * b_sky * b_lc
            blu_total_10yr = b_time_10yr * b_sky * b_lc

            # Exact T-independent posterior odds O_U^L = B_sky * (365.25 * R_L2 / R_U^2) * f_L(dt) * B_LC
            olu = b_sky * (rate_pref_gal_day * m.rate_ratio_vs_gal) * f_m * b_lc
            p_lens = float(expit(np.log(max(olu, 1e-300))))

            records.append(dict(
                model=m.name,
                event=event_name,
                delay_days=dt,
                r_map=r_map,
                f_L_per_day=f_m,
                f_L_ratio_vs_gal=f_m / f_gal,
                BLU_sky=b_sky,
                BLU_time_1yr=b_time_1yr,
                BLU_time_10yr=b_time_10yr,
                LC_reweight=lc_rw,
                LC_reweight_point=lc_rw_point,
                BLU_light=b_lc,
                BLU_total_1yr=blu_total_1yr,
                BLU_total_10yr=blu_total_10yr,
                rate_ratio_vs_gal=m.rate_ratio_vs_gal,
                OLU_total=olu,
                P_lens_pct=100.0 * p_lens,
            ))

    res_df = pd.DataFrame(records)
    res_df.to_csv(HERE / "single_trigger_cluster_BLU_all61.csv", index=False)

    top5_events = df["event"].head(5).tolist()
    top5_df = res_df[res_df["event"].isin(top5_events)].copy()
    top5_df.to_csv(HERE / "top5_cluster_vs_galaxy_comparison.csv", index=False)

    for rank, ev in enumerate(top5_events[:2], start=1):
        dt_ev = float(df.loc[df.event == ev, "time delay (days)"].iloc[0])
        rm_ev = float(df.loc[df.event == ev, "r_map_joint"].iloc[0])
        print(f"\n=== Top-{rank} Pair ({ev}, dt={dt_ev:.2f} d, r_map={rm_ev:.3f}) Across Models ===")
        sub = top5_df[top5_df.event == ev][
            ["model", "f_L_ratio_vs_gal", "BLU_time_1yr", "BLU_time_10yr",
             "LC_reweight", "BLU_light", "BLU_total_1yr", "BLU_total_10yr", "OLU_total", "P_lens_pct"]
        ]
        print(sub.to_string(index=False))

    print("\n=== Maximum BLU_total (1yr & 10yr) and OLU across all 61 pairs per model ===")
    max_rows = []
    for m in models:
        sub = res_df[res_df.model == m.name].sort_values("BLU_total_1yr", ascending=False)
        best = sub.iloc[0]
        n_blu1yr_gt1 = int((sub.BLU_total_1yr > 1.0).sum())
        n_blu10yr_gt1 = int((sub.BLU_total_10yr > 1.0).sum())
        n_btime1yr_gt1 = int((sub.BLU_time_1yr > 1.0).sum())
        med_f_ratio = float(sub.f_L_ratio_vs_gal.median())
        max_rows.append(dict(
            model=m.name, top_event=best.event, dt_d=best.delay_days,
            med_fL_ratio=med_f_ratio, n_Btime1yr_gt1=n_btime1yr_gt1,
            n_BLU1yr_gt1=n_blu1yr_gt1, n_BLU10yr_gt1=n_blu10yr_gt1,
            max_BLU_1yr=best.BLU_total_1yr, max_BLU_10yr=best.BLU_total_10yr,
            max_OLU=best.OLU_total, max_Plens_pct=best.P_lens_pct,
        ))
    max_df = pd.DataFrame(max_rows)
    max_df.to_csv(HERE / "model_max_summary.csv", index=False)
    print(max_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # 5. Publication-quality diagnostic plots
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    colors = {
        "Galaxy_LeR": "#203956",
        "Shan2026_Cluster_Det": "#d95f02",
        "Shan2026_Cluster_Full": "#e7298a",
        "GWLMC_GrpClust_GRB": "#1b9e77",
        "GWLMC_Cluster_GRB": "#7570b3",
        "Vujeva2025_MassiveCl": "#a6761d",
    }
    lstyles = {
        "Galaxy_LeR": "-",
        "Shan2026_Cluster_Det": "-",
        "Shan2026_Cluster_Full": "--",
        "GWLMC_GrpClust_GRB": "-",
        "GWLMC_Cluster_GRB": "-.",
        "Vujeva2025_MassiveCl": ":",
    }
    short_names = {
        "Galaxy_LeR": "Galaxy (LeR)",
        "Shan2026_Cluster_Det": "Shan+26 (Det)",
        "Shan2026_Cluster_Full": "Shan+26 (Full)",
        "GWLMC_GrpClust_GRB": "GW-LMC (Grp+Cl)",
        "GWLMC_Cluster_GRB": "GW-LMC (Cluster)",
        "Vujeva2025_MassiveCl": "Vujeva+25 (Massive)",
    }

    # Figure 1: Time-delay and magnification-ratio distributions
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), layout="constrained")
    logdt_grid = np.linspace(-2.5, 4.0, 500)
    dt_grid = 10.0**logdt_grid
    # Unlensed 1-yr pair delay PDF in log10(dt)
    p_u_1yr = np.where(dt_grid < T_1YR_DAYS,
                       np.log(10.0) * dt_grid * 2.0 * (T_1YR_DAYS - dt_grid) / (T_1YR_DAYS**2), 0.0)
    p_u_10yr = np.where(dt_grid < T_10YR_DAYS,
                        np.log(10.0) * dt_grid * 2.0 * (T_10YR_DAYS - dt_grid) / (T_10YR_DAYS**2), 0.0)
    h_u1 = axes[0].fill_between(logdt_grid, 0, p_u_1yr, color="0.86", label="Unlensed ($T=1$ yr)")
    h_u10, = axes[0].plot(logdt_grid, p_u_10yr, color="0.52", lw=1.1, ls=":", label="Unlensed ($T=10$ yr)")
    for m in models:
        p_log10 = np.log(10.0) * dt_grid * m.f_dt(dt_grid)
        lw = 2.4 if m.name == "Galaxy_LeR" else 1.7
        axes[0].plot(logdt_grid, p_log10, color=colors[m.name], ls=lstyles[m.name], lw=lw)
    h_band = axes[0].axvspan(np.log10(df["time delay (days)"].min()), np.log10(df["time delay (days)"].max()),
                             color="#4c72b0", alpha=0.12, label="61 short-GRB pairs (2.9–59.7 d)")
    axes[0].axvline(np.log10(365.25), color="0.40", ls="--", lw=0.9)
    axes[0].text(np.log10(365.25) + 0.06, 1.08, "1 yr", fontsize=8.5, color="0.35")
    axes[0].set_xlabel(r"$\log_{10}(\Delta t / \mathrm{day})$")
    axes[0].set_ylabel(r"$p(\log_{10}\Delta t)$")
    axes[0].set_xlim(-2.5, 4.0)
    axes[0].set_ylim(0, 1.25)
    axes[0].legend(handles=[h_u1, h_u10, h_band], frameon=False, fontsize=8.0, loc="upper left")
    axes[0].set_title("Time-delay distributions: Galaxy vs. Cluster models")

    logr_grid = np.linspace(np.log10(0.05), np.log10(5.0), 400)
    y_eval = logr_grid * np.log(10.0)
    for m in models:
        p_log10r = np.log(10.0) * m.marginal_y_pdf(y_eval)
        lw = 2.4 if m.name == "Galaxy_LeR" else 1.7
        axes[1].plot(logr_grid, p_log10r, color=colors[m.name], ls=lstyles[m.name], lw=lw, label=m.label)
    axes[1].axvline(0.0, color="0.55", ls=":", lw=0.9)
    axes[1].set_xlabel(r"$\log_{10}(r = |\mu_2/\mu_1|)$")
    axes[1].set_ylabel(r"$p(\log_{10} r)$")
    axes[1].set_xlim(np.log10(0.05), np.log10(5.0))
    axes[1].set_ylim(0, 1.75)
    axes[1].set_title("Relative magnification distributions")
    axes[1].legend(frameon=False, fontsize=7.6, loc="upper left")
    fig.savefig(HERE / "fig_cluster_distributions.pdf")
    fig.savefig(HERE / "fig_cluster_distributions.png", dpi=180)
    plt.close(fig)

    # Figure 2: Top-5 pairs BLU_total (1-yr) and OLU_total on clean log-scale axes
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")
    x_pos = np.arange(len(top5_events))
    short_labels = [
        f"{e.split(' / ')[0].replace('GRB', '')}\n/{e.split(' / ')[1].replace('GRB', '')}\n({df.loc[df.event == e, 'time delay (days)'].iloc[0]:.1f} d)"
        for e in top5_events
    ]
    width = 0.13
    for idx, m in enumerate(models):
        sub = top5_df[top5_df.model == m.name].set_index("event").loc[top5_events]
        offset = (idx - (len(models) - 1) / 2.0) * width
        axes[0].bar(x_pos + offset, sub["BLU_total_1yr"].values,
                    width=width, color=colors[m.name], label=short_names[m.name], alpha=0.90)
    axes[0].set_yscale("log")
    axes[0].set_ylim(10.0, 3e6)
    axes[0].axhline(1.0, color="0.3", ls=":", lw=1.0)
    axes[0].set_xticks(x_pos, short_labels, fontsize=8.0)
    axes[0].set_ylabel(r"$\mathcal{B}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ (1-yr baseline)")
    axes[0].set_title("Top-5 single-trigger short-GRB pairs: Total Bayes factor")
    axes[0].legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")

    for idx, m in enumerate(models):
        sub = top5_df[top5_df.model == m.name].set_index("event").loc[top5_events]
        offset = (idx - (len(models) - 1) / 2.0) * width
        axes[1].bar(x_pos + offset, sub["OLU_total"].values,
                    width=width, color=colors[m.name], label=short_names[m.name], alpha=0.90)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-5, 3.0)
    axes[1].axhline(1.0, color="0.25", ls="--", lw=1.1)
    axes[1].text(4.38, 1.18, r"$\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}=1$", ha="right", va="bottom",
                 fontsize=8.5, color="0.25")
    axes[1].set_xticks(x_pos, short_labels, fontsize=8.0)
    axes[1].set_ylabel(r"$\mathcal{O}^{\mathrm{L}}_{\mathrm{U,\Omega,\Delta t,LC}}$ (window-independent)")
    axes[1].set_title("Top-5 pairs: Implied posterior odds (with cluster rates)")
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper right", bbox_to_anchor=(1.0, 0.87))
    fig.savefig(HERE / "fig_cluster_blu_comparison.pdf")
    fig.savefig(HERE / "fig_cluster_blu_comparison.png", dpi=180)
    plt.close(fig)
    print("\nSaved CSVs and figures to", HERE)


if __name__ == "__main__":
    main()
