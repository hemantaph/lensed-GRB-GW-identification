"""Conditional galaxy rankings at the four published joint-fit modes.

Run with PYTHONPATH="" in the ler environment. The saved region tables supply
sky densities. Neither a regional maximum nor a regional sum updates GRB odds.
"""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import gaussian_kde, norm

from run_four_candidates_blu import LER_DIR, OUT_DIR, SDSS_DR17_MATCHES_150901
from lens_association_lib import LerLensPriorKDE

# Chronological later / earlier count-rate ratios from the joint fits in paper/main.tex
EVENTS = [
    ("090819607 / 090924625", "overlap90_GRB090819607_GRB090924625", 36.01766832199792, 1.127),
    ("150901924 / 150923297", "overlap90_GRB150901924_GRB150923297", 21.372820753997072, 1.692),
    ("GRB 210812A", "overlap90_GRB210812A", 33.292 / 86400, 0.24564560522315815),
    ("GRB 950830", "90_GRB950830", 0.400 / 86400, 0.7009216863860872),
]


def main():
    prior = LerLensPriorKDE(LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
                            LER_DIR / "n_unlensed_param_detectable_powerlaw.json")
    for population in ["unlensed_powerlaw", "lensed_powerlaw_60_600sigma"]:
        meta = json.loads((LER_DIR / f"meta_{population}.json").read_text())
        print(population, "detectable:", meta["detectable_events"][-1],
              "rate/yr:", meta["total_rate"][-1])
        if population.startswith("lensed"):
            print("Exactly-two-image rate/yr:",
                  meta["total_rate"][-1] * len(prior.zl) / meta["detectable_events"][-1])
        else:
            assert len(prior.zs_unlensed) == meta["detectable_events"][-1]

    # log(zs-zl) enforces the source ordering. Logit maps the dispersion
    # interval onto the real line. All projections share the full KDE bandwidth.
    sig_min, sig_max = 60., 600.
    logit_sigma = logit((prior.sigma - sig_min) / (sig_max - sig_min))
    kde = gaussian_kde([prior.log_dt, np.log(prior.mu_ratio), prior.log_zl,
                        logit_sigma, np.log(prior.zs - prior.zl)],
                       bw_method=lambda k: 1.25 * k.scotts_factor())
    timing = kde.marginal([0, 1])
    timing_z = kde.marginal([0, 1, 2])
    timing_z_sig = kde.marginal([0, 1, 2, 3])
    z_sig = kde.marginal([2, 3])
    z = kde.marginal([2])
    rows = []
    for event, table, dt, ratio in EVENTS:
        data = pd.read_csv(OUT_DIR / f"lenses_{table}.csv")
        point = np.log([dt, ratio])
        p_timing = timing(point).item()
        near_dt = np.abs(prior.log_dt - point[0]) <= np.log(2)
        near_ratio = np.abs(np.log(prior.mu_ratio) - point[1]) <= np.log(1.25)
        n_local = int((near_dt & near_ratio).sum())
        for galaxy in data[data.type == "galaxy"].itertuples():
            spec = SDSS_DR17_MATCHES_150901.get(galaxy.name, {}) if event.startswith("150901") else {}
            if spec.get("sdss_class") == "QSO":
                continue
            zl = spec.get("z_spec", galaxy.zlens)
            sigma = spec.get("sigma", np.nan)
            sigma_err = spec.get("sigma_err", np.nan)
            b_z = b_sig_proxy = 1.
            if np.isfinite(zl):
                log_z = np.log(zl)
                p_tz = timing_z([*point, log_z]).item()
                b_z = p_tz / (p_timing * prior.kde_log_zl_cat(log_z).item())
            if np.isfinite(sigma):
                # lenscat lacks a joint dispersion background. Use the simulated
                # unconditional p(sigma | zl) only as an explicit sensitivity model.
                grid = np.linspace(-20, 20, 801)
                measurement = norm.pdf(sigma, sig_min + (sig_max - sig_min) * expit(grid), sigma_err)
                zz = np.full_like(grid, log_z)
                numerator = timing_z_sig([np.full_like(grid, point[0]),
                                          np.full_like(grid, point[1]), zz, grid]) / p_tz
                denominator = z_sig([zz, grid]) / z(log_z).item()
                b_sig_proxy = np.trapz(measurement * numerator, grid) / np.trapz(measurement * denominator, grid)
            rows.append(dict(event=event, name=galaxy.name, grading=galaxy.grading,
                             ra_deg=galaxy.RA_deg, dec_deg=galaxy.DEC_deg,
                             near_duplicate=galaxy.is_near_dup_30arcsec,
                             delay_days=dt, later_over_earlier=ratio, n_near_delay=int(near_dt.sum()),
                             n_near_delay_and_ratio=n_local, zl=zl, sigma_kms=sigma, sigma_err_kms=sigma_err,
                             B_sky=galaxy.B_sky_given_L, B_zl=b_z,
                             sky_zl_score=galaxy.B_sky_given_L * b_z,
                             B_sigma_given_zl_proxy=b_sig_proxy,
                             sky_zl_sigma_proxy_score=galaxy.B_sky_given_L * b_z * b_sig_proxy))
    results = pd.DataFrame(rows).sort_values(["event", "sky_zl_score"], ascending=[True, False])
    results.to_csv(OUT_DIR / "four_candidates_conditional_association.csv", index=False)
    print(results.groupby("event", sort=False).head(1).to_string(index=False))


if __name__ == "__main__":
    main()
