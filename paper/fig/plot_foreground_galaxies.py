"""2x2 RA-Dec sky-map + foreground lens-galaxy + color-inverted optical cutout figure
for the four leading lensed-GRB candidates in paper/main.tex.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEARCH = ROOT / "galaxy_lens_search"
SKYDIR = SEARCH / "skymaps"
sys.path.insert(0, str(SEARCH))
from lens_association_lib import build_fisher_healpix_map

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "pdf.fonttype": 42,
})


def invert_cutout(path: Path, gamma: float = 0.85) -> np.ndarray:
    """Load RGB cutout and invert colors so black sky -> crisp white background."""
    img = plt.imread(path).astype(float)
    if img.max() > 1.0:
        img /= 255.0
    # Slight gamma stretch before inversion so faint galaxies/arcs stay crisp on white
    inv = 1.0 - np.clip(img, 0.0, 1.0) ** gamma
    return np.clip(inv, 0.0, 1.0)


def credible_levels(p: np.ndarray, probs=(0.90, 0.50)) -> list[float]:
    order = np.argsort(-p)
    csum = np.cumsum(p[order])
    return [float(p[order[min(np.searchsorted(csum, q), len(p) - 1)]]) for q in probs]


def eval_grid(p: np.ndarray, ra_grid: np.ndarray, dec_grid: np.ndarray, nest: bool = False) -> np.ndarray:
    ra_mod = np.mod(ra_grid, 360.0)
    return hp.get_interp_val(p, ra_mod, dec_grid, lonlat=True, nest=nest)


def wrap_ra_near(ra: np.ndarray | float, center: float) -> np.ndarray | float:
    return center + ((np.asarray(ra) - center + 180.0) % 360.0 - 180.0)


def add_inverted_inset(
    ax: plt.Axes,
    inset_rect: list[float],
    img_path: Path,
    ra_pt: float,
    dec_pt: float,
    label: str,
    border_color: str,
    conn_corner_inset: tuple[float, float],
) -> None:
    """Place a color-inverted 30'' cutout inset and link it to (ra_pt, dec_pt)."""
    ins = ax.inset_axes(inset_rect)
    inv = invert_cutout(img_path)
    ins.imshow(inv, extent=(-15, 15, -15, 15), alpha=0.95)
    # 5'' scale bar (dark on white inverted background)
    ins.plot([-12.5, -7.5], [-12.2, -12.2], color="black", lw=1.6)
    ins.text(-10.0, -10.8, r"$5''$", color="black", fontsize=6.5, ha="center", va="bottom",
             bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=0.3))
    # Subtle crosshair around center
    for (x0, x1), (y0, y1) in [((-5.5, -2.5), (0, 0)), ((2.5, 5.5), (0, 0)),
                               ((0, 0), (-5.5, -2.5)), ((0, 0), (2.5, 5.5))]:
        ins.plot([x0, x1], [y0, y1], color=border_color, lw=0.9, alpha=0.85)
    ins.set(xticks=[], yticks=[])
    for sp in ins.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(1.4)
    ins.text(
        0.5, 0.96, label, transform=ins.transAxes,
        ha="center", va="top", fontsize=6.4, color=border_color, fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0),
    )

    # Crisp thin leader arrow from inset corner to galaxy sky coordinates
    con = ConnectionPatch(
        xyA=conn_corner_inset, coordsA=ins.transAxes,
        xyB=(ra_pt, dec_pt), coordsB=ax.transData,
        color=border_color, lw=1.1, ls="-", alpha=0.88,
        arrowstyle="-|>", mutation_scale=10,
        shrinkB=5.0,
        zorder=8,
    )
    ax.add_artist(con)


def main() -> None:
    rows = pd.read_csv(SEARCH / "four_candidates_ler_consistent.csv")

    # Load all four sky maps
    maps_09 = np.load(SKYDIR / "090819_090924_maps.npy")       # RING, nside=128
    maps_15 = np.load(SKYDIR / "150901_150923_maps.npy")       # RING, nside=128
    maps_21 = np.load(SKYDIR / "GRB210812A_ep1_ep2.npy")       # RING, nside=128
    batse_95 = build_fisher_healpix_map(323.10, -52.34, math.hypot(3.20, 1.60), nside=128)
    p95_ring = hp.reorder(batse_95["prob"], n2r=True)

    panels = [
        {
            "event": "090819607 / 090924625",
            "title": r"(a) GRB 090819607 / 090924625 ($\Delta t = 36.02\,$d)",
            "maps": [maps_09[0], maps_09[1]],
            "map_labels": ["GRB 090819607", "GRB 090924625"],
            "ra_center": 56.0,
            "ra_lim": (108.0, 4.0),   # astronomical RA decreases left->right
            "dec_lim": (-86.0, -40.0),
            "top_gal": ("DESJ0346-6158 | J0346-6158 | DES J034637-615845", "DESJ0346-6158_dr10.jpg",
                        "DESJ0346$-$6158\n($z_l=0.70$, prob.)",
                        [0.03, 0.60, 0.27, 0.36], (1.0, 0.15)),
            "sec_gal": ("DESI-058.3305-62.4336 | 14889095", "02_DESI-058.3305-62.4336.jpg",
                        "DESI$-$058.33$-$62.43\n($z_l=0.63$, conf.)",
                        [0.70, 0.60, 0.27, 0.36], (0.0, 0.15)),
            "legend_loc": "lower left",
        },
        {
            "event": "150901924 / 150923297",
            "title": r"(b) GRB 150901924 / 150923297 ($\Delta t = 21.37\,$d)",
            "maps": [maps_15[0], maps_15[1]],
            "map_labels": ["GRB 150901924", "GRB 150923297"],
            "ra_center": 335.0,
            "ra_lim": (372.0, 292.0),
            "dec_lim": (-18.0, 34.0),
            "top_gal": ("223524+054738", "223524p054738_dr10.jpg", "223524+054738\n($z_l=0.36$, prob.)",
                        [0.03, 0.60, 0.27, 0.36], (1.0, 0.15)),
            "sec_gal": ("J2250+0657 | 597", "J2250p0657_dr10.jpg", "J2250+0657\n($z_l=0.46$, conf.)",
                        [0.03, 0.04, 0.27, 0.36], (1.0, 0.85)),
            "legend_loc": "upper right",
        },
        {
            "event": "GRB 210812A",
            "title": r"(c) GRB 210812A ($\Delta t = 33.29\,$s)",
            "maps": [maps_21[0], maps_21[1]],
            "map_labels": ["Episode 1", "Episode 2"],
            "ra_center": 38.0,
            "ra_lim": (82.0, -6.0),
            "dec_lim": (50.0, 88.0),
            "top_gal": ("J0122+7838", "07_J0122p7838.jpg", "J0122+7838\n(prob.)",
                        [0.70, 0.04, 0.27, 0.36], (0.20, 1.0)),
            "sec_gal": ("430", "08_430_Talbotp22.jpg", "430\n(prob., full-trig.)",
                        [0.03, 0.60, 0.27, 0.36], (1.0, 0.15)),
            "legend_loc": "lower left",
        },
        {
            "event": "GRB 950830",
            "title": r"(d) GRB 950830 / BATSE 3770 ($\Delta t = 0.400\,$s)",
            "maps": [p95_ring],
            "map_labels": ["BATSE 3770 (68% / 90%)"],
            "ra_center": 323.1,
            "ra_lim": (336.5, 309.7),
            "dec_lim": (-60.0, -44.5),
            "top_gal": ("J2136-5242", "J2136-5242_dr10.jpg", "J2136$-$5242\n(prob.)",
                        [0.03, 0.60, 0.27, 0.36], (1.0, 0.15)),
            "sec_gal": ("DESJ2127-5149", "DESJ2127-5149_dr10.jpg", "DESJ2127$-$5149\n($z_l=0.77$, conf.)",
                        [0.70, 0.60, 0.27, 0.36], (0.0, 0.15)),
            "legend_loc": "lower left",
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2), layout="constrained")
    c1, c2 = "#1b7883", "#d95f02"
    c_top, c_sec = "#b87300", "#b2182b"

    for ax, cfg in zip(axes.ravel(), panels):
        ev = cfg["event"]
        sub = rows[(rows["event"] == ev) & (~rows["near_duplicate"])].copy()
        ra_c = cfg["ra_center"]
        ra_hi, ra_lo = cfg["ra_lim"]
        dec_lo, dec_hi = cfg["dec_lim"]

        ra_vec = np.linspace(ra_lo, ra_hi, 320)
        dec_vec = np.linspace(dec_lo, dec_hi, 240)
        RA, DEC = np.meshgrid(ra_vec, dec_vec)

        maps = cfg["maps"]
        if len(maps) == 2:
            p_joint = maps[0] * maps[1]
            p_joint /= p_joint.sum()
            Z_bg = eval_grid(p_joint, RA, DEC)
            Z_bg_norm = Z_bg / (Z_bg.max() + 1e-30)
            ax.imshow(
                np.sqrt(np.clip(Z_bg_norm, 0, 1)),
                origin="lower",
                extent=(ra_lo, ra_hi, dec_lo, dec_hi),
                cmap="Blues",
                alpha=0.28,
                aspect="auto",
                zorder=0,
            )
            for p_m, col, lbl in zip(maps, [c1, c2], cfg["map_labels"]):
                Z_m = eval_grid(p_m, RA, DEC)
                lvls = sorted(credible_levels(p_m, (0.90, 0.50)))
                ax.contour(RA, DEC, Z_m, levels=lvls, colors=[col, col],
                           linestyles=["--", "-"], linewidths=[1.2, 1.6], zorder=2)
                ax.plot([], [], color=col, lw=1.6, label=f"{lbl} (50%/90%)")
        else:
            p_m = maps[0]
            Z_bg = eval_grid(p_m, RA, DEC)
            Z_bg_norm = Z_bg / (Z_bg.max() + 1e-30)
            ax.imshow(
                np.sqrt(np.clip(Z_bg_norm, 0, 1)),
                origin="lower",
                extent=(ra_lo, ra_hi, dec_lo, dec_hi),
                cmap="Blues",
                alpha=0.28,
                aspect="auto",
                zorder=0,
            )
            lvls = sorted(credible_levels(p_m, (0.90, 0.68)))
            ax.contour(RA, DEC, Z_bg, levels=lvls, colors=[c1, c1],
                       linestyles=["--", "-"], linewidths=[1.2, 1.6], zorder=2)
            ax.plot([], [], color=c1, lw=1.6, label=cfg["map_labels"][0])

        # Plot all matched lenscat galaxies in the 90% region
        sub["ra_w"] = wrap_ra_near(sub["ra_deg"].to_numpy(), ra_c)
        prob_g = sub[sub["grading"] != "confident"]
        conf_g = sub[sub["grading"] == "confident"]
        if len(prob_g):
            ax.scatter(prob_g["ra_w"], prob_g["dec_deg"], s=8, color="0.45", alpha=0.35,
                       edgecolors="none", zorder=3, label=f"Probable ({len(prob_g)})")
        if len(conf_g):
            ax.scatter(conf_g["ra_w"], conf_g["dec_deg"], s=16, marker="^", color=c_sec, alpha=0.55,
                       edgecolors="none", zorder=4, label=f"Confident ({len(conf_g)})")

        # Highlight top probable and top confident (or 2nd probable) + inverted cutout insets
        for key, col, mk, sz in [("top_gal", c_top, "*", 140), ("sec_gal", c_sec, "D", 55)]:
            gname, fname, lbl, rect, corner = cfg[key]
            g_row = sub[sub["name"] == gname].iloc[0]
            ra_pt = float(g_row["ra_w"])
            dec_pt = float(g_row["dec_deg"])
            ax.scatter([ra_pt], [dec_pt], s=sz, marker=mk, facecolor=col, edgecolor="white",
                       linewidth=0.9, zorder=7)
            add_inverted_inset(ax, rect, SEARCH / "cutouts" / fname, ra_pt, dec_pt, lbl, col, corner)

        ax.set_xlim(ra_hi, ra_lo)
        ax.set_ylim(dec_lo, dec_hi)
        # Format RA tick labels modulo 360 so 370 -> 10, -5 -> 355
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{int(round(x)) % 360}"))
        ax.set_xlabel("RA (deg)")
        ax.set_ylabel("Dec (deg)")
        ax.set_title(cfg["title"], fontweight="bold")
        ax.grid(alpha=0.2, ls=":")
        ax.legend(loc=cfg["legend_loc"], frameon=True, facecolor="white", framealpha=0.85,
                  edgecolor="0.8", handlelength=1.4, borderpad=0.35)

    fig.savefig(HERE / "foreground_galaxies.pdf", bbox_inches="tight")
    fig.savefig(HERE / "foreground_galaxies.png", dpi=180, bbox_inches="tight")
    print("Saved:", HERE / "foreground_galaxies.pdf")


if __name__ == "__main__":
    main()
