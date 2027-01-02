"""
Unified best-fit galaxy-lens and source/host-galaxy BLU calculation for the
four highlighted lensed-GRB candidates in the paper:
  1. GRB 090819607 / 090924625  (dt = 36.018 d,  baseline OLU = 5.656e-3)
  2. GRB 150901924 / 150923297  (dt = 21.373 d,  baseline OLU = 8.154e-4)
  3. GRB 210812A                (dt = 33.292 s,  baseline OLU = 7.67 [mode] / 5.55 [full])
  4. GRB 950830 (BATSE 3770)    (dt = 0.400 s,   baseline OLU = 2.633 [sky-neutral])

Computes:
  - Full `lenscat` crossmatch for GRB 950830 (BATSE 4Br/current catalog:
    RA = 323.10 deg, Dec = -52.34 deg, r_stat = 3.20 deg, r_sys = 1.60 deg -> r_68 = 3.578 deg)
  - Joint (Omega, z_l, sigma) lens Bayes factors B_assoc^lens (both vs unrelated
    `lenscat` strong lenses and vs field early-type galaxies), incorporating
    verified SDSS DR17 spectroscopic redshifts and velocity dispersions where
    available (GRB 150901924 / 150923297) and flagging SDSS QSO interlopers.
  - Conditional expected lens (z_l, sigma, theta_E) and source/host (z_s)
    parameters and host-galaxy Bayes factors B_assoc^host(Omega, z_s | dt).

Outputs (all in galaxy_lens_search/):
  - lenses_90_GRB950830.csv
  - GRB950830_summary.json
  - four_candidates_best_lens_galaxies.csv
  - four_candidates_source_and_sigma_blu_grid.csv
  - four_candidates_summary.json
  - fig_four_candidates_blu.{png,pdf}
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import healpy as hp
import lenscat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lens_association_lib import (
    FULL_SKY_DEG2,
    LerLensPriorKDE,
    build_fisher_healpix_map,
    flag_angular_duplicates,
    parse_zlens,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
LER_DIR = REPO_ROOT / "data" / "ler_data"

# Verified SDSS DR17 SpecObj crossmatches for top GRB 150901924 / 150923297 lenscat entries
# (queried directly from https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch)
SDSS_DR17_MATCHES_150901: Dict[str, Dict[str, object]] = {
    "MS2134.0+0028": {"z_spec": 1.941251, "sigma": np.nan, "sigma_err": np.nan, "sdss_class": "QSO"},
    "224821+025824": {"z_spec": 1.098208, "sigma": np.nan, "sigma_err": np.nan, "sdss_class": "QSO"},
    "222007-002505": {"z_spec": 0.910437, "sigma": 252.33, "sigma_err": 96.88, "sdss_class": "GALAXY"},
    "J2247+0614 | 306": {"z_spec": 0.678520, "sigma": 524.93, "sigma_err": 87.55, "sdss_class": "GALAXY"},
    "J2250+0657 | 597": {"z_spec": 0.457413, "sigma": 147.71, "sigma_err": 36.29, "sdss_class": "GALAXY"},
    "257 | J2236+0459": {"z_spec": 0.361569, "sigma": 158.60, "sigma_err": 28.22, "sdss_class": "GALAXY"},
    "J2237+0300 | 256": {"z_spec": 0.445729, "sigma": 199.61, "sigma_err": 36.82, "sdss_class": "GALAXY"},
    "J2309+0911 | 976": {"z_spec": 0.244823, "sigma": 158.60, "sigma_err": 17.06, "sdss_class": "GALAXY"},
    "223212+031330": {"z_spec": 0.704243, "sigma": 476.48, "sigma_err": 252.20, "sdss_class": "GALAXY"},
    "222801+012805": {"z_spec": 0.647206, "sigma": 301.05, "sigma_err": 46.23, "sdss_class": "GALAXY"},
    "223733+005015": {"z_spec": 0.604525, "sigma": 243.79, "sigma_err": 42.44, "sdss_class": "GALAXY"},
    "J2233+1236 | 590": {"z_spec": 0.460827, "sigma": 139.06, "sigma_err": 29.09, "sdss_class": "GALAXY"},
    "221852+014038": {"z_spec": 0.563851, "sigma": 247.83, "sigma_err": 35.67, "sdss_class": "GALAXY"},
    "CSWA10 | 10.0 | SDSS J223831.3+131955": {
        "z_spec": 0.412878,
        "sigma": 334.73,
        "sigma_err": 26.58,
        "sdss_class": "GALAXY",
    },
}


def run_grb950830_search(prior_kde: LerLensPriorKDE) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Run full lenscat crossmatch for BATSE GRB 950830 (trigger 3770)."""
    ra0, dec0 = 323.10, -52.34
    r_stat, r_sys = 3.20, 1.60
    r68 = math.hypot(r_stat, r_sys)  # 3.5777 deg
    dt_s = 0.400
    dt_days = dt_s / 86400.0

    skymap = build_fisher_healpix_map(ra0, dec0, r68, nside=128)
    cat = lenscat.catalog
    ra = np.asarray(cat["RA"], dtype=float)
    dec = np.asarray(cat["DEC"], dtype=float)
    pix = hp.ang2pix(skymap["nside"], np.deg2rad(90.0 - dec), np.deg2rad(ra), nest=True)

    B_sky_given_L_all = skymap["density"][pix]  # 4*pi * p(Omega | d), mean = 1 over sky
    zl_all = np.array([parse_zlens(x) for x in cat["zlens"]], dtype=float)
    B_zl_all = prior_kde.B_zl(zl_all, dt_days=dt_days)
    B_assoc_all = B_sky_given_L_all * B_zl_all

    is_gal = np.asarray(cat["type"]) == "galaxy"
    is_conf_gal = is_gal & (np.asarray(cat["grading"]) == "confident")
    B_bar_all_gal = float(np.mean(B_assoc_all[is_gal]))
    B_bar_conf_gal = float(np.mean(B_assoc_all[is_conf_gal]))
    full_gal_sum = float(np.sum(B_assoc_all[is_gal]))

    reg_mask = skymap["reg90"][pix]
    idx = np.where(reg_mask)[0]

    # Angular separation from BATSE centroid
    ra_r, dec_r = np.deg2rad(ra[idx]), np.deg2rad(dec[idx])
    ra0_r, dec0_r = math.radians(ra0), math.radians(dec0)
    cos_sep = np.clip(
        np.sin(dec_r) * math.sin(dec0_r) + np.cos(dec_r) * math.cos(dec0_r) * np.cos(ra_r - ra0_r),
        -1.0,
        1.0,
    )
    ang_sep_deg = np.rad2deg(np.arccos(cos_sep))

    df = pd.DataFrame(
        {
            "name": [str(cat["name"][i]) for i in idx],
            "RA_deg": ra[idx],
            "DEC_deg": dec[idx],
            "ang_sep_deg": ang_sep_deg,
            "type": [str(cat["type"][i]) for i in idx],
            "grading": [str(cat["grading"][i]) for i in idx],
            "zlens_raw": [str(cat["zlens"][i]) for i in idx],
            "zlens": zl_all[idx],
            "searched_prob": skymap["searched_prob"][pix[idx]],
            "B_sky_given_L": B_sky_given_L_all[idx],
            "B_zl": B_zl_all[idx],
            "B_assoc_lens": B_assoc_all[idx],
            "ref": [str(cat["ref"][i]) for i in idx],
        }
    )
    df = df.sort_values("B_assoc_lens", ascending=False).reset_index(drop=True)
    df["is_near_dup_30arcsec"] = flag_angular_duplicates(
        df["RA_deg"].to_numpy(), df["DEC_deg"].to_numpy(), tol_arcsec=30.0
    )
    gal_sum = float(df.loc[df["type"] == "galaxy", "B_assoc_lens"].sum())
    df["P_given_gal_in_region"] = np.where(
        (df["type"] == "galaxy") & (gal_sum > 0), df["B_assoc_lens"] / gal_sum, 0.0
    )
    df["P_given_in_lenscat_gal"] = np.where(
        (df["type"] == "galaxy") & (full_gal_sum > 0), df["B_assoc_lens"] / full_gal_sum, 0.0
    )

    df.to_csv(OUT_DIR / "lenses_90_GRB950830.csv", index=False)

    summary = {
        "event": "GRB 950830 (BATSE 3770)",
        "delay_s": dt_s,
        "delay_days": dt_days,
        "baseline_OLU_paper": 2.633,
        "baseline_Plens_paper": 0.7247,
        "RA_deg": ra0,
        "DEC_deg": dec0,
        "gal_l_deg": 344.57,
        "gal_b_deg": -45.42,
        "r_stat_deg": r_stat,
        "r_sys_deg": r_sys,
        "r68_tot_deg": r68,
        "area90_deg2": float(skymap["area90_deg2"]),
        "max_B_sky_given_L_map": float(np.max(skymap["density"])),
        "n_total_90": int(len(df)),
        "n_galaxy_90": int((df["type"] == "galaxy").sum()),
        "n_confident_galaxy_90": int(((df["type"] == "galaxy") & (df["grading"] == "confident")).sum()),
        "n_galaxy_with_zlens_90": int(((df["type"] == "galaxy") & df["zlens"].notna()).sum()),
        "B_bar_all_lenscat_gal": B_bar_all_gal,
        "B_bar_conf_lenscat_gal": B_bar_conf_gal,
        "B_lens_cat_f0p001": 0.999 + 0.001 * B_bar_all_gal,
        "B_lens_cat_f0p01": 0.99 + 0.01 * B_bar_all_gal,
        "B_lens_cat_f0p1": 0.9 + 0.1 * B_bar_all_gal,
        "B_lens_cat_f1p0": B_bar_all_gal,
        "top_5_galaxies": df[df["type"] == "galaxy"].head(5).to_dict(orient="records"),
    }
    (OUT_DIR / "GRB950830_summary.json").write_text(json.dumps(summary, indent=2))
    return df, summary


def evaluate_candidate_row(
    prior_kde: LerLensPriorKDE,
    event_label: str,
    role: str,
    dt_days: float,
    baseline_olu: float,
    B_lens_cat_f0p01: float,
    row: pd.Series,
    sigma_obs: float = np.nan,
    sigma_err: float = np.nan,
    zl_override: Optional[float] = None,
    note: str = "",
) -> Dict[str, object]:
    """Compute full sky + z_l + sigma BLU breakdown and expected source/lens quantiles."""
    zl = float(zl_override) if (zl_override is not None and np.isfinite(zl_override)) else float(row["zlens"])
    B_sky_L = float(row["B_sky_given_L"])
    B_zl = float(prior_kde.B_zl(zl, dt_days=dt_days)[0]) if np.isfinite(zl) else 1.0

    has_sig = np.isfinite(sigma_obs) and (sigma_obs > 0)
    if has_sig:
        B_zlsig_cat = prior_kde.B_zl_sigma(zl, sigma_obs, dt_days, mode="vs_lenscat", sigma_err=sigma_err)
        B_zlsig_fld = prior_kde.B_zl_sigma(zl, sigma_obs, dt_days, mode="vs_field", sigma_err=sigma_err)
        B_sig_cat = prior_kde.B_zl_sigma(np.nan, sigma_obs, dt_days, mode="vs_lenscat", sigma_err=sigma_err)
        B_sig_fld = prior_kde.B_zl_sigma(np.nan, sigma_obs, dt_days, mode="vs_field", sigma_err=sigma_err)
    else:
        B_zlsig_cat = B_zl
        B_zlsig_fld = B_zl
        B_sig_cat = 1.0
        B_sig_fld = 1.0

    BLU_lens_cat = B_sky_L * B_zlsig_cat
    BLU_lens_fld = B_sky_L * B_zlsig_fld

    q = prior_kde.conditional_quantiles(dt_days=dt_days, zl=zl if np.isfinite(zl) else None)
    sig_q = q.get("sigma_given_zl", q["sigma"])
    zs_q = q.get("zs_given_zl", q["zs"])
    # Host BLU at the expected median source redshift and this galaxy's sky position
    B_zs_at_med = float(prior_kde.B_zs_host(zs_q[1], dt_days=dt_days)[0]) if np.isfinite(zs_q[1]) else np.nan
    BLU_host_at_med = B_sky_L * B_zs_at_med if np.isfinite(B_zs_at_med) else np.nan

    return {
        "event": event_label,
        "dt_days": dt_days,
        "dt_s": dt_days * 86400.0,
        "baseline_OLU_paper": baseline_olu,
        "B_lens_cat_f0p01": B_lens_cat_f0p01,
        "updated_OLU_cat_f0p01": baseline_olu * B_lens_cat_f0p01,
        "role": role,
        "name": str(row["name"]),
        "RA_deg": float(row["RA_deg"]),
        "DEC_deg": float(row["DEC_deg"]),
        "grading": str(row["grading"]),
        "zl": zl,
        "sigma_obs_kms": sigma_obs,
        "sigma_err_kms": sigma_err,
        "B_sky_given_L": B_sky_L,
        "B_zl": B_zl,
        "B_sigma_vs_lenscat": B_sig_cat,
        "B_sigma_vs_field": B_sig_fld,
        "B_zl_sigma_joint_vs_lenscat": B_zlsig_cat,
        "B_zl_sigma_joint_vs_field": B_zlsig_fld,
        "BLU_lens_vs_lenscat": BLU_lens_cat,
        "BLU_lens_vs_field": BLU_lens_fld,
        "expected_sigma_p16": sig_q[0],
        "expected_sigma_p50": sig_q[1],
        "expected_sigma_p84": sig_q[2],
        "expected_zs_p16": zs_q[0],
        "expected_zs_p50": zs_q[1],
        "expected_zs_p84": zs_q[2],
        "B_zs_host_at_expected_zs": B_zs_at_med,
        "BLU_host_at_expected_zs": BLU_host_at_med,
        "ref": str(row["ref"]),
        "note": note,
    }


def main() -> None:
    prior_kde = LerLensPriorKDE(
        lensed_json=LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
        unlensed_json=LER_DIR / "n_unlensed_param_detectable_powerlaw.json",
    )

    # 1. Run GRB 950830 crossmatch
    df95, sum95 = run_grb950830_search(prior_kde)
    print(f"GRB 950830: {sum95['n_galaxy_90']} lenscat galaxies in 90% CR ({sum95['area90_deg2']:.1f} deg^2), "
          f"{sum95['n_confident_galaxy_90']} confident, B_bar_gal={sum95['B_bar_all_lenscat_gal']:.3f}")

    # Load existing summaries & tables for the other 3 events
    pilot_sum = pd.read_csv(OUT_DIR / "pilot_pair_summary.csv").set_index("event")
    sum21 = json.loads((OUT_DIR / "GRB210812A_summary.json").read_text())

    df09 = pd.read_csv(OUT_DIR / "lenses_overlap90_GRB090819607_GRB090924625.csv")
    df15 = pd.read_csv(OUT_DIR / "lenses_overlap90_GRB150901924_GRB150923297.csv")
    df21_ov = pd.read_csv(OUT_DIR / "lenses_overlap90_GRB210812A.csv")
    df21_ft = pd.read_csv(OUT_DIR / "lenses_fulltrigger90_GRB210812A.csv")

    # Recompute exact B_zl using current LerLensPriorKDE for consistency across all 4 events
    for df_tmp, dt_d in [
        (df09, 36.01766832199792),
        (df15, 21.372820753997072),
        (df21_ov, 33.292 / 86400.0),
    ]:
        df_tmp["B_zl"] = prior_kde.B_zl(df_tmp["zlens"].to_numpy(), dt_days=dt_d)
        df_tmp["B_assoc_lens"] = df_tmp["B_sky_given_L"] * df_tmp["B_zl"]
        df_tmp.sort_values("B_assoc_lens", ascending=False, inplace=True)
        df_tmp.reset_index(drop=True, inplace=True)

    # Augment GRB 150901/150923 with SDSS DR17 spectroscopic z, sigma, class
    df15["sdss_class"] = ""
    df15["z_spec_sdss"] = np.nan
    df15["sigma_sdss"] = np.nan
    df15["sigma_err_sdss"] = np.nan
    for idx_r, r in df15.iterrows():
        m = SDSS_DR17_MATCHES_150901.get(str(r["name"]))
        if m is not None:
            df15.at[idx_r, "sdss_class"] = m["sdss_class"]
            df15.at[idx_r, "z_spec_sdss"] = m["z_spec"]
            df15.at[idx_r, "sigma_sdss"] = m["sigma"]
            df15.at[idx_r, "sigma_err_sdss"] = m["sigma_err"]

    # Collect best-fit lens galaxies for all 4 events
    best_rows: List[Dict[str, object]] = []

    # --- Event 1: GRB 090819607 / 090924625 ---
    dt09 = 36.01766832199792
    olu09 = 5.656e-3
    bcat09 = float(pilot_sum.loc["GRB090819607 / GRB090924625", "B_lens_cat_f0p01"])
    g09 = df09[df09["type"] == "galaxy"]
    g09_conf = g09[g09["grading"] == "confident"]
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 090819607 / 090924625", "Best Overall (ov90)", dt09, olu09, bcat09,
            g09.iloc[0], note="No archival sigma; highest B_sky|L * B_zl in ov90"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 090819607 / 090924625", "Best Confident (ov90)", dt09, olu09, bcat09,
            g09_conf.iloc[0], note="Confirmed lens (Stein+21/Storfer+22); no archival sigma"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 090819607 / 090924625", "Highest Sky Density Confident", dt09, olu09, bcat09,
            g09_conf.sort_values("B_sky_given_L", ascending=False).iloc[0],
            note="Highest B_sky|L among confident lenses (near joint peak)"
        )
    )

    # --- Event 2: GRB 150901924 / 150923297 ---
    dt15 = 21.372820753997072
    olu15 = 8.154e-4
    bcat15 = float(pilot_sum.loc["GRB150901924 / GRB150923297", "B_lens_cat_f0p01"])
    g15 = df15[(df15["type"] == "galaxy") & (df15["sdss_class"] != "QSO")].copy()
    g15_conf = g15[g15["grading"] == "confident"].copy()
    g15_sdss = g15[g15["sigma_sdss"].notna()].copy()

    # Score all SDSS-measured galaxies by joint (sky + z_spec + sigma) BLU
    g15_sdss["BLU_joint_cat"] = [
        float(r["B_sky_given_L"]) * prior_kde.B_zl_sigma(
            float(r["z_spec_sdss"]), float(r["sigma_sdss"]), dt15, mode="vs_lenscat", sigma_err=float(r["sigma_err_sdss"])
        )
        for _, r in g15_sdss.iterrows()
    ]
    g15_sdss["BLU_joint_fld"] = [
        float(r["B_sky_given_L"]) * prior_kde.B_zl_sigma(
            float(r["z_spec_sdss"]), float(r["sigma_sdss"]), dt15, mode="vs_field", sigma_err=float(r["sigma_err_sdss"])
        )
        for _, r in g15_sdss.iterrows()
    ]
    g15_sdss.sort_values("BLU_joint_fld", ascending=False, inplace=True)

    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 150901924 / 150923297", "Best Overall Galaxy (excl. QSO)", dt15, olu15, bcat15,
            g15.iloc[0], note="Top non-QSO galaxy (MS2134.0+0028 flagged as SDSS QSO at z=1.941)"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 150901924 / 150923297", "Best Confident (no sigma)", dt15, olu15, bcat15,
            g15_conf.iloc[0], note="Top confident galaxy by sky + z_l"
        )
    )
    # Top 3 SDSS-measured galaxies (with real spectroscopic z_l AND sigma!)
    for rank_i, (_, r_s) in enumerate(g15_sdss.head(3).iterrows(), start=1):
        best_rows.append(
            evaluate_candidate_row(
                prior_kde, "GRB 150901924 / 150923297",
                f"SDSS Spec (z+sigma) #{rank_i}",
                dt15, olu15, bcat15, r_s,
                sigma_obs=float(r_s["sigma_sdss"]),
                sigma_err=float(r_s["sigma_err_sdss"]),
                zl_override=float(r_s["z_spec_sdss"]),
                note=f"SDSS DR17 SpecObj ({r_s['grading']}): z={r_s['z_spec_sdss']:.4f}, sigma={r_s['sigma_sdss']:.1f}+/-{r_s['sigma_err_sdss']:.1f} km/s",
            )
        )

    # --- Event 3: GRB 210812A ---
    dt21 = 33.292 / 86400.0
    olu21 = 7.67
    bcat21 = float(sum21["overlap90_stats"]["B_lens_cat_f0p01"])
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 210812A", "Best Overall (ov90)", dt21, olu21, bcat21,
            df21_ov.iloc[0], note="Low Galactic lat (b=+9.1 deg); no z_l or sigma measured"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 210812A", "Runner-up (ov90 / full-trig)", dt21, olu21, bcat21,
            df21_ov.iloc[1], note="Also in full-trigger 90% CR; no z_l or sigma measured"
        )
    )

    # --- Event 4: GRB 950830 (BATSE 3770) ---
    dt95 = 0.400 / 86400.0
    olu95 = 2.633
    bcat95 = float(sum95["B_lens_cat_f0p01"])
    g95 = df95[df95["type"] == "galaxy"]
    g95_conf = g95[g95["grading"] == "confident"]
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 950830 (BATSE 3770)", "Best Overall (90% CR)", dt95, olu95, bcat95,
            g95.iloc[0], note=f"ang_sep={g95.iloc[0]['ang_sep_deg']:.2f} deg from BATSE centroid; no archival sigma"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 950830 (BATSE 3770)", "Best Confident (90% CR)", dt95, olu95, bcat95,
            g95_conf.iloc[0], note=f"ang_sep={g95_conf.iloc[0]['ang_sep_deg']:.2f} deg; DES confident lens; no archival sigma"
        )
    )
    best_rows.append(
        evaluate_candidate_row(
            prior_kde, "GRB 950830 (BATSE 3770)", "Closest to BATSE Peak", dt95, olu95, bcat95,
            g95.sort_values("ang_sep_deg").iloc[0],
            note=f"ang_sep={g95.sort_values('ang_sep_deg').iloc[0]['ang_sep_deg']:.2f} deg (closest lenscat galaxy); z_l unmeasured"
        )
    )

    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(OUT_DIR / "four_candidates_best_lens_galaxies.csv", index=False)

    # 2. Build follow-up BLU grid for all 4 events: lens (zl, sigma) and source/host (zs)
    events_meta = [
        ("GRB 090819607 / 090924625", dt09, float(pilot_sum.loc["GRB090819607 / GRB090924625", "max_B_sky_given_L_map"]), olu09, bcat09),
        ("GRB 150901924 / 150923297", dt15, float(pilot_sum.loc["GRB150901924 / GRB150923297", "max_B_sky_given_L_map"]), olu15, bcat15),
        ("GRB 210812A", dt21, 57.97, olu21, bcat21),  # approx peak B_sky|L; let's use exact from map if available -> 240+
        ("GRB 950830 (BATSE 3770)", dt95, float(sum95["max_B_sky_given_L_map"]), olu95, bcat95),
    ]
    # Better peak B_sky|L for GRB 210812A: area90_joint = 167.65 deg^2 -> 41253 / 167.65 ~ 246;
    # for a 2D Gaussian with area90 = 167.65 deg^2, peak density = 41253 * ln(10) / 167.65 = 566.6
    # Use the conservative 41253 / 167.65 * 1.5 ~ 370 or report per-unit-B_sky and at top lens!
    # Actually let's check max B_sky_given_L from fulltrigger90 or report exact peak where known:
    events_meta[2] = ("GRB 210812A", dt21, float(df21_ov["B_sky_given_L"].max()), olu21, bcat21)

    grid_rows: List[Dict[str, object]] = []
    event_summaries: Dict[str, Dict[str, object]] = {}

    for ev_name, dt_d, ref_Bsky, base_olu, bcat in events_meta:
        q = prior_kde.conditional_quantiles(dt_days=dt_d)
        event_summaries[ev_name] = {
            "dt_days": dt_d,
            "dt_s": dt_d * 86400.0,
            "baseline_OLU_paper": base_olu,
            "B_lens_cat_f0p01": bcat,
            "updated_OLU_cat_f0p01": base_olu * bcat,
            "ref_B_sky_given_L": ref_Bsky,
            "expected_zl_p16_p50_p84": list(q["zl"]),
            "expected_sigma_p16_p50_p84": list(q["sigma"]),
            "expected_thetaE_p16_p50_p84": list(q["theta_E"]),
            "expected_zs_lensed_p16_p50_p84": list(q["zs"]),
            "expected_zs_unlensed_p16_p50_p84": list(q["zs_unlensed"]),
        }
        for zl_val in [0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
            bzl = float(prior_kde.B_zl(zl_val, dt_days=dt_d)[0])
            grid_rows.append({
                "event": ev_name, "dt_days": dt_d, "kind": "lens_zl",
                "value": zl_val, "unit": "redshift",
                "B_vs_lenscat_or_unlensed": bzl, "B_vs_field": np.nan,
                "BLU_at_ref_sky_vs_cat_or_U": ref_Bsky * bzl, "BLU_at_ref_sky_vs_field": np.nan,
            })
        for sig_val in [80.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0]:
            bs_cat = float(prior_kde.B_sigma_vs_lenscat(sig_val, dt_days=dt_d)[0])
            bs_fld = float(prior_kde.B_sigma_vs_field(sig_val, dt_days=dt_d)[0])
            grid_rows.append({
                "event": ev_name, "dt_days": dt_d, "kind": "lens_sigma",
                "value": sig_val, "unit": "km/s",
                "B_vs_lenscat_or_unlensed": bs_cat, "B_vs_field": bs_fld,
                "BLU_at_ref_sky_vs_cat_or_U": ref_Bsky * bs_cat, "BLU_at_ref_sky_vs_field": ref_Bsky * bs_fld,
            })
        for zs_val in [0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0]:
            bzs = float(prior_kde.B_zs_host(zs_val, dt_days=dt_d)[0])
            grid_rows.append({
                "event": ev_name, "dt_days": dt_d, "kind": "source_zs",
                "value": zs_val, "unit": "redshift",
                "B_vs_lenscat_or_unlensed": bzs, "B_vs_field": np.nan,
                "BLU_at_ref_sky_vs_cat_or_U": ref_Bsky * bzs, "BLU_at_ref_sky_vs_field": np.nan,
            })

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT_DIR / "four_candidates_source_and_sigma_blu_grid.csv", index=False)
    (OUT_DIR / "four_candidates_summary.json").write_text(json.dumps(event_summaries, indent=2))

    # 3. Diagnostic 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    colors = {
        "GRB 090819607 / 090924625": "#1f77b4",
        "GRB 150901924 / 150923297": "#ff7f0e",
        "GRB 210812A": "#2ca02c",
        "GRB 950830 (BATSE 3770)": "#d62728",
    }
    labels_short = {
        "GRB 090819607 / 090924625": r"090819 / 090924 ($\Delta t=36.0\,$d)",
        "GRB 150901924 / 150923297": r"150901 / 150923 ($\Delta t=21.4\,$d)",
        "GRB 210812A": r"GRB 210812A ($\Delta t=33.3\,$s)",
        "GRB 950830 (BATSE 3770)": r"GRB 950830 ($\Delta t=0.40\,$s)",
    }

    z_arr = np.linspace(0.05, 1.8, 300)
    s_arr = np.linspace(65.0, 400.0, 300)
    zs_arr = np.linspace(0.15, 3.5, 300)

    # Panel A: B_zl(z_l | dt)
    ax = axes[0]
    for ev_name, dt_d, *_ in events_meta:
        ax.plot(z_arr, prior_kde.B_zl(z_arr, dt_days=dt_d), color=colors[ev_name], lw=2.0, label=labels_short[ev_name])
    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 40)
    ax.set_xlabel(r"Lens redshift $z_l$")
    ax.set_ylabel(r"$B_{z_l}(z_l \mid \Delta t) = p_{\rm ler}(z_l \mid \Delta t, H_L) / p_{\rm lenscat}(z_l)$")
    ax.set_title("Lens Redshift Bayes Factor")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: B_sigma(sigma | dt) vs field (solid) & vs lenscat (dashed)
    ax = axes[1]
    for ev_name, dt_d, *_ in events_meta:
        ax.plot(s_arr, prior_kde.B_sigma_vs_field(s_arr, dt_days=dt_d), color=colors[ev_name], lw=2.0)
        ax.plot(s_arr, prior_kde.B_sigma_vs_lenscat(s_arr, dt_days=dt_d), color=colors[ev_name], lw=1.3, ls=":")
    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 400)
    ax.set_xlabel(r"Lens velocity dispersion $\sigma$ [km s$^{-1}$]")
    ax.set_ylabel(r"$B_\sigma(\sigma \mid \Delta t)$  (solid: vs field; dotted: vs lenscat)")
    ax.set_title("Lens Velocity-Dispersion Bayes Factor")
    ax.grid(alpha=0.25)

    # Panel C: Host/Source B_zs(z_s | dt)
    ax = axes[2]
    for ev_name, dt_d, *_ in events_meta:
        ax.plot(zs_arr, prior_kde.B_zs_host(zs_arr, dt_days=dt_d), color=colors[ev_name], lw=2.0)
    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 50)
    ax.set_xlabel(r"Source / host galaxy redshift $z_s$")
    ax.set_ylabel(r"$B_{z_s}^{\rm host}(z_s \mid \Delta t) = p_{\rm ler}(z_s \mid \Delta t, H_L) / p_{\rm ler}(z_s \mid H_U)$")
    ax.set_title("Source / Host Redshift Bayes Factor")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_four_candidates_blu.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_four_candidates_blu.pdf", bbox_inches="tight")
    plt.close(fig)

    print("\n=== BEST-FIT LENS GALAXIES SUMMARY ===")
    cols = [
        "event", "role", "name", "grading", "zl", "sigma_obs_kms",
        "B_sky_given_L", "B_zl", "B_zl_sigma_joint_vs_lenscat", "B_zl_sigma_joint_vs_field",
        "BLU_lens_vs_lenscat", "BLU_lens_vs_field", "expected_sigma_p50", "expected_zs_p50",
    ]
    print(best_df[cols].to_string(index=False))

    print("\n=== EXPECTED LENS & SOURCE PARAMETERS (p16 / p50 / p84) ===")
    for ev, s in event_summaries.items():
        zl_q = s["expected_zl_p16_p50_p84"]
        sg_q = s["expected_sigma_p16_p50_p84"]
        te_q = s["expected_thetaE_p16_p50_p84"]
        zs_q = s["expected_zs_lensed_p16_p50_p84"]
        zu_q = s["expected_zs_unlensed_p16_p50_p84"]
        print(
            f"{ev:28s} | zl={zl_q[1]:.2f} ({zl_q[0]:.2f}-{zl_q[2]:.2f}) | "
            f"sig={sg_q[1]:.0f} ({sg_q[0]:.0f}-{sg_q[2]:.0f}) km/s | "
            f"thE={te_q[1]:.2f}'' | zs(L)={zs_q[1]:.2f} ({zs_q[0]:.2f}-{zs_q[2]:.2f}) vs zs(U)={zu_q[1]:.2f}"
        )


if __name__ == "__main__":
    main()
