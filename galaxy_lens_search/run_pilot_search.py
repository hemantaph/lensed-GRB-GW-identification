"""
Pilot galaxy-lens and host-galaxy association search for the top 3 short-GRB
lensed pair candidates:
  1. GRB090819607 / GRB090924625  (dt = 36.02 d)
  2. GRB231012231 / GRB231024556  (dt = 12.33 d)
  3. GRB150901924 / GRB150923297  (dt = 21.37 d)

Uses:
  - Fermi-GBM HEALPix sky maps
  - `lenscat` strong-lens catalog (32,838 entries)
  - `ler` detectable lensed (60_600sigma, n_det == 2) & unlensed short-GRB KDE priors
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from lens_association_lib import (
    FULL_SKY_DEG2,
    LerLensPriorKDE,
    compute_pair_sky_products,
    crossmatch_lenscat_pair,
    load_gbm_healpix_map,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
LER_DIR = REPO_ROOT / "data" / "ler_data"
NODE_DIR = REPO_ROOT / "short_grb_node_analysis"
SKY_MAP_DIR = Path(
    os.environ.get(
        "GRB_SKY_MAP_DIR",
        "/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/sky_maps",
    )
)

PILOT_PAIRS = [
    {
        "pair_id": "GRB090819607_GRB090924625",
        "earlier_grb": "GRB090819607",
        "later_grb": "GRB090924625",
        "map1": "glg_healpix_all_bn090819607_v00.fit",
        "map2": "glg_healpix_all_bn090924625_v00.fit",
        "summary_json": NODE_DIR / "top1_GRB090819607_GRB090924625_summary.json",
    },
    {
        "pair_id": "GRB231012231_GRB231024556",
        "earlier_grb": "GRB231012231",
        "later_grb": "GRB231024556",
        "map1": "glg_healpix_all_bn231012231_v00.fit",
        "map2": "glg_healpix_all_bn231024556_v00.fit",
        "summary_json": NODE_DIR / "top2_GRB231012231_GRB231024556_summary.json",
    },
    {
        "pair_id": "GRB150901924_GRB150923297",
        "earlier_grb": "GRB150901924",
        "later_grb": "GRB150923297",
        "map1": "glg_healpix_all_bn150901924_v00.fit",
        "map2": "glg_healpix_all_bn150923297_v00.fit",
        "summary_json": NODE_DIR / "top3_GRB150901924_GRB150923297_summary.json",
    },
]


def verify_kde_normalizations(kde: LerLensPriorKDE, dt_test: float = 21.37) -> None:
    """Sanity-check that all 1D marginal and conditional KDEs integrate to ~1."""
    z_grid = np.linspace(0.005, 5.0, 2000)
    zs_grid = np.linspace(0.005, 7.0, 2000)
    s_grid = np.linspace(30.0, 700.0, 2000)
    t_grid = np.linspace(0.005, 10.0, 2000)

    checks = {
        "p_ler(zl)": trapezoid(kde.pdf_zl_lensed(z_grid), z_grid),
        f"p_ler(zl | dt={dt_test}d)": trapezoid(kde.pdf_zl_lensed(z_grid, dt_days=dt_test), z_grid),
        "p_lenscat(zl)": trapezoid(kde.pdf_zl_lenscat_bg(z_grid), z_grid),
        "p_ler(sigma)": trapezoid(kde.pdf_sigma_lensed(s_grid), s_grid),
        f"p_ler(sigma | dt={dt_test}d)": trapezoid(kde.pdf_sigma_lensed(s_grid, dt_days=dt_test), s_grid),
        f"p_ler(theta_E | dt={dt_test}d)": trapezoid(kde.pdf_thetaE_lensed(t_grid, dt_days=dt_test), t_grid),
        f"p_ler(zs | dt={dt_test}d)": trapezoid(kde.pdf_zs_lensed(zs_grid, dt_days=dt_test), zs_grid),
        "p_ler(zs | H_U)": trapezoid(kde.pdf_zs_unlensed(zs_grid), zs_grid),
    }
    print("=== KDE Normalization Checks ===")
    for name, val in checks.items():
        print(f"  integral {name:30s} = {val:.4f}")
        assert 0.95 <= val <= 1.05, f"KDE normalization out of bounds for {name}: {val}"


def main() -> None:
    print("Building ler KDE priors (60_600sigma detectable lensed + powerlaw detectable unlensed)...")
    prior_kde = LerLensPriorKDE(
        lensed_json=LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
        unlensed_json=LER_DIR / "n_unlensed_param_detectable_powerlaw.json",
    )
    verify_kde_normalizations(prior_kde)

    summary_rows = []
    full_json_summary = {}

    # Typical field-galaxy surface density down to r < 24 mag (~2.5e4 deg^-2, e.g. LSST/HSC)
    # and spectroscopic/GLADE-like bright galaxy density (~20 deg^-2 for r < 18)
    GAL_DENSITY_R24_PER_DEG2 = 2.5e4
    GAL_DENSITY_R18_PER_DEG2 = 20.0

    for cfg in PILOT_PAIRS:
        pid = cfg["pair_id"]
        g1, g2 = cfg["earlier_grb"], cfg["later_grb"]
        prev = json.loads(cfg["summary_json"].read_text())
        dt_days = float(prev["delay_days"])
        olu_tsl = float(prev["OLU_tsl_joint"])
        blu_tsl = float(prev["BLU_tsl_joint"])

        map1 = load_gbm_healpix_map(SKY_MAP_DIR / cfg["map1"])
        map2 = load_gbm_healpix_map(SKY_MAP_DIR / cfg["map2"])
        pair_sky = compute_pair_sky_products(map1, map2)

        df_ov, stats_ov = crossmatch_lenscat_pair(
            map1, map2, pair_sky, prior_kde, dt_days=dt_days, region="overlap90"
        )
        df_jt, stats_jt = crossmatch_lenscat_pair(
            map1, map2, pair_sky, prior_kde, dt_days=dt_days, region="joint90"
        )

        # Save full ranked lens tables
        ov_csv = OUT_DIR / f"lenses_overlap90_{pid}.csv"
        jt_csv = OUT_DIR / f"lenses_joint90_{pid}.csv"
        df_ov.to_csv(ov_csv, index=False)
        df_jt.to_csv(jt_csv, index=False)

        # Top galaxy lens candidate in overlap90
        gal_ov = df_ov[df_ov["type"] == "galaxy"]
        top_gal = gal_ov.iloc[0].to_dict() if len(gal_ov) > 0 else {}
        conf_gal_ov = gal_ov[gal_ov["grading"] == "confident"]
        top_conf_gal = conf_gal_ov.iloc[0].to_dict() if len(conf_gal_ov) > 0 else {}

        # Host-galaxy chance-coincidence estimate in overlap90
        ov_area = pair_sky["overlap90_deg2"]
        jt_area = pair_sky["joint90_deg2"]
        n_host_r24_ov = ov_area * GAL_DENSITY_R24_PER_DEG2
        n_host_r18_ov = ov_area * GAL_DENSITY_R18_PER_DEG2

        # Peak sky-at-point factor inside the joint sky map
        max_B_sky_given_L_map = float(pair_sky["density_joint"].max())

        row = {
            "event": f"{g1} / {g2}",
            "delay_days": dt_days,
            "B_sky": pair_sky["B_sky"],
            "BLU_tsl_joint": blu_tsl,
            "OLU_tsl_joint": olu_tsl,
            "area90_1_deg2": map1["area90_deg2"],
            "area90_2_deg2": map2["area90_deg2"],
            "overlap90_deg2": ov_area,
            "joint90_deg2": jt_area,
            "ov90_n_total": stats_ov["n_total"],
            "ov90_n_unique_30arcsec": stats_ov["n_unique_30arcsec"],
            "ov90_n_galaxy": stats_ov["n_galaxy"],
            "ov90_n_cluster": stats_ov["n_cluster"],
            "ov90_n_group": stats_ov["n_group"],
            "ov90_n_confident_all": stats_ov["n_confident_all"],
            "ov90_n_confident_galaxy": stats_ov["n_confident_galaxy"],
            "ov90_n_galaxy_with_zlens": stats_ov["n_galaxy_with_zlens"],
            "joint90_n_total": stats_jt["n_total"],
            "joint90_n_galaxy": stats_jt["n_galaxy"],
            "joint90_n_cluster": stats_jt["n_cluster"],
            "joint90_n_confident_galaxy": stats_jt["n_confident_galaxy"],
            "top_gal_name": top_gal.get("name", ""),
            "top_gal_grading": top_gal.get("grading", ""),
            "top_gal_zlens": top_gal.get("zlens", np.nan),
            "top_gal_B_sky_given_L": top_gal.get("B_sky_given_L", np.nan),
            "top_gal_B_zl": top_gal.get("B_zl", np.nan),
            "top_gal_B_assoc_lens": top_gal.get("B_assoc_lens", np.nan),
            "top_gal_P_in_lenscat": top_gal.get("P_given_in_lenscat_gal", np.nan),
            "top_conf_gal_name": top_conf_gal.get("name", ""),
            "top_conf_gal_zlens": top_conf_gal.get("zlens", np.nan),
            "top_conf_gal_B_assoc_lens": top_conf_gal.get("B_assoc_lens", np.nan),
            "B_bar_all_lenscat_gal": stats_ov["B_bar_all_lenscat_gal"],
            "B_bar_conf_lenscat_gal": stats_ov["B_bar_conf_lenscat_gal"],
            "B_lens_cat_f0p01": stats_ov["B_lens_cat_f0p01"],
            "B_lens_cat_f0p1": stats_ov["B_lens_cat_f0p1"],
            "B_lens_cat_f1p0": stats_ov["B_lens_cat_f1p0"],
            "OLU_with_lenscat_f0p01": olu_tsl * stats_ov["B_lens_cat_f0p01"],
            "max_B_sky_given_L_map": max_B_sky_given_L_map,
            "est_field_hosts_r24_ov90": n_host_r24_ov,
            "est_field_hosts_r18_ov90": n_host_r18_ov,
        }
        summary_rows.append(row)
        full_json_summary[pid] = {
            "summary": row,
            "overlap90_stats": stats_ov,
            "joint90_stats": stats_jt,
            "top5_galaxy_overlap90": gal_ov.head(5)[
                ["name", "RA_deg", "DEC_deg", "grading", "zlens", "B_sky_given_L", "B_zl", "B_assoc_lens", "P_given_in_lenscat_gal"]
            ].to_dict(orient="records"),
            "top5_confident_galaxy_overlap90": conf_gal_ov.head(5)[
                ["name", "RA_deg", "DEC_deg", "zlens", "B_sky_given_L", "B_zl", "B_assoc_lens", "P_given_in_lenscat_gal"]
            ].to_dict(orient="records"),
        }

        print(f"\n================ {g1} / {g2} (dt = {dt_days:.2f} d) ================")
        print(f"  B_sky = {pair_sky['B_sky']:.3f} | OLU_tsl = {olu_tsl:.3e}")
        print(f"  Overlap 90% CR: {ov_area:.2f} deg2 -> {stats_ov['n_total']} lenscat lenses "
              f"({stats_ov['n_galaxy']} gal, {stats_ov['n_cluster']} clu, {stats_ov['n_group']} grp; "
              f"{stats_ov['n_confident_galaxy']} confident gal; {stats_ov['n_galaxy_with_zlens']} gal w/ z_l)")
        print(f"  Joint   90% CR: {jt_area:.2f} deg2 -> {stats_jt['n_total']} lenscat lenses "
              f"({stats_jt['n_galaxy']} gal, {stats_jt['n_cluster']} clu; {stats_jt['n_confident_galaxy']} confident gal)")
        print(f"  Est. field host galaxies in overlap 90% CR: ~{n_host_r24_ov:.2e} (r<24), ~{n_host_r18_ov:.1e} (r<18)")
        print(f"  Catalog-marginalized B_bar (all lenscat gal) = {stats_ov['B_bar_all_lenscat_gal']:.3f} "
              f"(confident gal = {stats_ov['B_bar_conf_lenscat_gal']:.3f})")
        print(f"  B_lens^cat: f=0.01 -> {stats_ov['B_lens_cat_f0p01']:.4f}, f=0.1 -> {stats_ov['B_lens_cat_f0p1']:.4f}, f=1.0 -> {stats_ov['B_lens_cat_f1p0']:.4f}")
        if len(gal_ov) > 0:
            print("  Top 5 galaxy lenses in overlap 90% CR:")
            for _, r in gal_ov.head(5).iterrows():
                zl_str = f"{r['zlens']:.3f}" if np.isfinite(r["zlens"]) else "  n/a"
                print(
                    f"    {r['name']:22s} ({r['grading']:9s}) z_l={zl_str} | "
                    f"B_sky|L={r['B_sky_given_L']:6.2f}, B_zl={r['B_zl']:5.2f}, "
                    f"B_assoc={r['B_assoc_lens']:7.2f}, P(k|in_cat)={100*r['P_given_in_lenscat_gal']:5.2f}%"
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "pilot_pair_summary.csv", index=False)
    with open(OUT_DIR / "pilot_pair_summary.json", "w") as f:
        json.dump(full_json_summary, f, indent=2, default=lambda x: None if (isinstance(x, float) and np.isnan(x)) else x)

    # Follow-up parameter sensitivity table (for zl, sigma, theta_E, and host zs)
    sens_rows = []
    for cfg in PILOT_PAIRS:
        prev = json.loads(cfg["summary_json"].read_text())
        dt_days = float(prev["delay_days"])
        ev = f"{cfg['earlier_grb']} / {cfg['later_grb']}"
        for zl_val in [0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
            sens_rows.append(
                {
                    "event": ev,
                    "delay_days": dt_days,
                    "parameter": "zl",
                    "value": zl_val,
                    "unit": "redshift",
                    "B_vs_lenscat_or_unlensed": float(prior_kde.B_zl(zl_val, dt_days=dt_days)[0]),
                    "B_vs_field": np.nan,
                }
            )
        for sig_val in [100.0, 150.0, 200.0, 250.0, 300.0, 350.0]:
            sens_rows.append(
                {
                    "event": ev,
                    "delay_days": dt_days,
                    "parameter": "sigma",
                    "value": sig_val,
                    "unit": "km/s",
                    "B_vs_lenscat_or_unlensed": float(prior_kde.B_sigma_vs_lenscat(sig_val, dt_days=dt_days)[0]),
                    "B_vs_field": float(prior_kde.B_sigma_vs_field(sig_val, dt_days=dt_days)[0]),
                }
            )
        for te_val in [0.2, 0.5, 0.8, 1.2, 2.0]:
            sens_rows.append(
                {
                    "event": ev,
                    "delay_days": dt_days,
                    "parameter": "theta_E",
                    "value": te_val,
                    "unit": "arcsec",
                    "B_vs_lenscat_or_unlensed": float(prior_kde.B_thetaE_vs_lenscat(te_val, dt_days=dt_days)[0]),
                    "B_vs_field": np.nan,
                }
            )
        for zs_val in [0.3, 0.6, 1.0, 1.5, 2.0, 3.0]:
            sens_rows.append(
                {
                    "event": ev,
                    "delay_days": dt_days,
                    "parameter": "zs_host",
                    "value": zs_val,
                    "unit": "redshift",
                    "B_vs_lenscat_or_unlensed": float(prior_kde.B_zs_host(zs_val, dt_days=dt_days)[0]),
                    "B_vs_field": np.nan,
                }
            )
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "followup_sensitivity_grid.csv", index=False)
    print("\nSaved pilot_pair_summary.csv, pilot_pair_summary.json, followup_sensitivity_grid.csv, and per-pair lens CSVs.")


if __name__ == "__main__":
    main()
