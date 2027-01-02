"""
Fetch real astronomical optical cutouts (DESI Legacy Survey DR10, with Pan-STARRS1 DR1
and DSS2 Color fallback) for the best-associated lens galaxies across:
  - Multi-trigger pairs: GRB090819607/090924625, GRB231012231/231024556, GRB150901924/150923297
  - Single-trigger event: GRB 210812A (bn210812699)

Outputs:
  - galaxy_lens_search/cutouts/<id>.jpg
  - galaxy_lens_search/best_associated_galaxies.csv
  - galaxy_lens_search/fig_best_associated_galaxies.{png,pdf}
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from lens_association_lib import LerLensPriorKDE, parse_zlens

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
CUTOUT_DIR = OUT_DIR / "cutouts"
CUTOUT_DIR.mkdir(exist_ok=True)
LER_DIR = REPO_ROOT / "data" / "ler_data"

# Best associated galaxy targets (overall #1 + confident #1 where available)
TARGETS = [
    # Row 1: Multi-trigger pairs #1 & #3
    {
        "category": "Multi-trigger #1",
        "event": "GRB090819607 / 090924625",
        "dt_days": 36.017668,
        "role": "Best Overall (ov90)",
        "name": "J0404-5949",
        "ra": 61.1909,
        "dec": -59.8194,
        "grading": "probable",
        "zl": 1.10,
        "B_sky_L": 242.74,
        "ref": "Moustakas et al. (2012)",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Multi-trigger #1",
        "event": "GRB090819607 / 090924625",
        "dt_days": 36.017668,
        "role": "Best Confident (ov90)",
        "name": "DESI-058.3305-62.4336",
        "ra": 58.3305,
        "dec": -62.4336,
        "grading": "confident",
        "zl": 0.628,
        "B_sky_L": 304.49,
        "ref": "Storfer+22 / Stein+21",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Multi-trigger #3",
        "event": "GRB150901924 / 150923297",
        "dt_days": 21.372821,
        "role": "Best Overall (ov90)",
        "name": "MS2134.0+0028",
        "ra": 324.1611,
        "dec": 0.6981,
        "grading": "probable",
        "zl": 1.936,
        "B_sky_L": 19.54,
        "ref": "Gioia et al. (1990)",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Multi-trigger #3",
        "event": "GRB150901924 / 150923297",
        "dt_days": 21.372821,
        "role": "Best Confident (ov90)",
        "name": "224842+052217",
        "ra": 342.1774,
        "dec": 5.3716,
        "grading": "confident",
        "zl": 0.904,
        "B_sky_L": 101.96,
        "ref": "arXiv:2312.07333",
        "fov_arcsec": 30.0,
    },
    # Row 2: Multi-trigger pair #2 & Single-trigger GRB 210812A
    {
        "category": "Multi-trigger #2",
        "event": "GRB231012231 / 231024556",
        "dt_days": 12.325160,
        "role": "Best Overall (ov90)",
        "name": "NSCS J013043+070253",
        "ra": 22.6802,
        "dec": 7.0478,
        "grading": "probable",
        "zl": np.nan,
        "B_sky_L": 94.85,
        "ref": "Lopes et al. (2004)",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Multi-trigger #2",
        "event": "GRB231012231 / 231024556",
        "dt_days": 12.325160,
        "role": "Best Confident (joint90)",
        "name": "J0152+1825",
        "ra": 28.2221,
        "dec": 18.4211,
        "grading": "confident",
        "zl": 0.218,
        "B_sky_L": 228.88,
        "ref": "Talbot+20 / Moustakas+12",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Single-trigger",
        "event": "GRB 210812A (33.3 s)",
        "dt_days": 33.292 / 86400.0,
        "role": "Best Overall (ov90)",
        "name": "J0122+7838",
        "ra": 20.7333,
        "dec": 78.6486,
        "grading": "probable",
        "zl": np.nan,
        "B_sky_L": 30.37,
        "ref": "Moustakas et al. (2012)",
        "fov_arcsec": 30.0,
    },
    {
        "category": "Single-trigger",
        "event": "GRB 210812A (33.3 s)",
        "dt_days": 33.292 / 86400.0,
        "role": "Best in Full-Trig 90%",
        "name": "430 (Talbot+22)",
        "ra": 56.6673,
        "dec": 68.0516,
        "grading": "probable",
        "zl": np.nan,
        "B_sky_L": 25.46,
        "ref": "Talbot et al. (2022)",
        "fov_arcsec": 30.0,
    },
]


def is_blank_image(img: Image.Image) -> bool:
    """Return True if an image cutout is empty/black (outside survey footprint)."""
    arr = np.asarray(img.convert("RGB"), dtype=float)
    return float(arr.std()) < 3.0 or float(arr.mean()) < 2.0


def fetch_cutout(ra: float, dec: float, fov_arcsec: float = 30.0) -> tuple[Image.Image, str]:
    """Try DESI Legacy Survey DR10 -> Pan-STARRS1 DR1 -> DSS2 Color."""
    pixscale = fov_arcsec / 180.0
    fov_deg = fov_arcsec / 3600.0
    candidates = [
        (
            "DESI Legacy DR10",
            f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&pixscale={pixscale:.4f}&size=180",
        ),
        (
            "Pan-STARRS1 DR1",
            f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/PanSTARRS/DR1/color-z-zg-g&ra={ra:.6f}&dec={dec:.6f}&width=180&height=180&fov={fov_deg:.6f}&format=jpg",
        ),
        (
            "DSS2 Color",
            f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DSS2/color&ra={ra:.6f}&dec={dec:.6f}&width=180&height=180&fov={fov_deg:.6f}&format=jpg",
        ),
    ]
    headers = {"User-Agent": "Mozilla/5.0 (Antigravity-GRB-Lens-Search)"}
    for survey, url in candidates:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if not is_blank_image(img):
                return img, survey
        except Exception as exc:
            print(f"    [{survey}] failed for ({ra:.3f}, {dec:+.3f}): {exc}")
    # Last resort: blank placeholder
    return Image.new("RGB", (180, 180), color=(20, 20, 20)), "No optical coverage"


def main() -> None:
    kde = LerLensPriorKDE(
        lensed_json=LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
        unlensed_json=LER_DIR / "n_unlensed_param_detectable_powerlaw.json",
    )

    records = []
    images = []

    for i, t in enumerate(TARGETS):
        zl = t["zl"]
        b_zl = float(kde.B_zl(zl, dt_days=t["dt_days"])[0]) if np.isfinite(zl) else 1.0
        b_assoc = t["B_sky_L"] * b_zl
        img, survey = fetch_cutout(t["ra"], t["dec"], t["fov_arcsec"])
        safe_name = t["name"].replace(" ", "_").replace("/", "_").replace("+", "p").replace("(", "").replace(")", "")
        img_path = CUTOUT_DIR / f"{i+1:02d}_{safe_name}.jpg"
        img.save(img_path, quality=92)
        print(f"  [{i+1}/8] {t['name']:24s} ({t['event']}) -> {survey} | B_zl={b_zl:.2f}, B_assoc={b_assoc:.2f}")

        rec = dict(t)
        rec["B_zl"] = b_zl
        rec["B_assoc_lens"] = b_assoc
        rec["survey"] = survey
        rec["cutout_file"] = str(img_path.relative_to(OUT_DIR))
        records.append(rec)
        images.append((img, rec))

    pd.DataFrame(records).to_csv(OUT_DIR / "best_associated_galaxies.csv", index=False)

    # Assemble 2x4 gallery figure
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.4), constrained_layout=True)
    fig.suptitle(
        "Best-Associated Strong-Lens Galaxies: Multi-Trigger Pairs & Single-Trigger GRB 210812A ($30'' \\times 30''$ Optical Cutouts)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (img, rec) in zip(axes.ravel(), images):
        ax.imshow(img)
        h, w = img.size[1], img.size[0]
        # Crosshair ticks around center (leaving center unobstructed)
        cx, cy = w / 2.0, h / 2.0
        gap, arm = 10, 22
        for (x0, x1, y0, y1) in [
            (cx - arm, cx - gap, cy, cy),
            (cx + gap, cx + arm, cy, cy),
            (cx, cx, cy - arm, cy - gap),
            (cx, cx, cy + gap, cy + arm),
        ]:
            ax.plot([x0, x1], [y0, y1], color="#00ffcc", lw=1.1, alpha=0.85)

        # 5" scale bar at bottom-left
        px_per_arcsec = w / rec["fov_arcsec"]
        bar_px = 5.0 * px_per_arcsec
        ax.plot([12, 12 + bar_px], [h - 14, h - 14], color="white", lw=2.5)
        ax.text(12 + bar_px / 2.0, h - 20, "5\"", color="white", fontsize=8.5,
                ha="center", va="bottom", fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.45, pad=1, edgecolor="none"))

        # Survey badge at top-left
        ax.text(6, 12, rec["survey"], color="white", fontsize=7.5, ha="left", va="top",
                bbox=dict(facecolor="black", alpha=0.6, pad=2, edgecolor="none"))

        # Grading badge at top-right
        gcol = "#2ecc71" if rec["grading"] == "confident" else "#f39c12"
        ax.text(w - 6, 12, rec["grading"].upper(), color="black", fontsize=7.5, fontweight="bold",
                ha="right", va="top", bbox=dict(facecolor=gcol, alpha=0.9, pad=2, edgecolor="none"))

        # Info box at bottom-right
        zl_txt = f"z_l={rec['zl']:.3f}" if np.isfinite(rec["zl"]) else "z_l=n/a"
        info = f"{zl_txt} | B_assoc={rec['B_assoc_lens']:.1f}"
        ax.text(w - 6, h - 8, info, color="white", fontsize=7.8, ha="right", va="bottom",
                bbox=dict(facecolor="black", alpha=0.65, pad=2, edgecolor="none"))

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{rec['category']}: {rec['event']}\n{rec['name']} [{rec['role']}]",
            fontsize=9.2,
            pad=5,
        )

    fig.savefig(OUT_DIR / "fig_best_associated_galaxies.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_best_associated_galaxies.pdf", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved fig_best_associated_galaxies.{png,pdf} and best_associated_galaxies.csv.")


if __name__ == "__main__":
    main()
