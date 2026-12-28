from __future__ import annotations

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from gdt.core.background.binned import Polynomial
from gdt.core.background.fitter import BackgroundFitter
from gdt.missions.fermi.gbm.localization import hitl_model
from gdt.missions.fermi.gbm.localization.dol.legacy_dol import legacy_DoL
from gdt.missions.fermi.gbm.trigdat import Trigdat
from gdt.missions.fermi.time import Time


DEFAULT_DATA_DIR = Path(
    "/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs"
)
LOCALIZATION_ENERGY_RANGE = (50.0, 300.0)

EPISODES = {
    "GRB081122A": (
        "081122520",
        [
            ((-3.0, 6.0), [(-20.0, -5.0), (24.0, 40.0)]),
            ((10.0, 19.0), [(-20.0, -5.0), (24.0, 40.0)]),
        ],
    ),
    "GRB081126A": (
        "081126899",
        [
            ((-4.0, 8.0), [(-20.0, -8.0), (12.0, 25.0), (42.0, 60.0)]),
            ((28.0, 40.0), [(-20.0, -8.0), (12.0, 25.0), (42.0, 60.0)]),
        ],
    ),
    "GRB090717A": (
        "090717034",
        [
            ((-3.0, 25.0), [(-20.0, -5.0), (28.0, 38.0), (70.0, 80.0)]),
            ((40.0, 68.0), [(-20.0, -5.0), (28.0, 38.0), (70.0, 80.0)]),
        ],
    ),
    "GRB110517B": (
        "110517573",
        [
            ((-3.0, 8.0), [(-20.0, -5.0), (10.0, 13.0), (28.0, 40.0)]),
            ((15.0, 26.0), [(-20.0, -5.0), (10.0, 13.0), (28.0, 40.0)]),
        ],
    ),
    "GRB200716C": (
        "200716957",
        [
            ((0.0, 1.0), [(-20.0, -5.0), (10.0, 30.0)]),
            ((2.0, 3.0), [(-20.0, -5.0), (10.0, 30.0)]),
        ],
    ),
    "GRB210812A": (
        "210812699",
        [
            ((-2.0, 7.0), [(-20.0, -5.0), (10.0, 25.0), (45.0, 60.0)]),
            # Active TRIGDAT emission interval (5 bins: 32.64-37.76 s); avoids
            # trailing background in [32, 41] s that pushes legacy_DoL 95 deg off.
            ((32.6, 37.8), [(-20.0, -5.0), (10.0, 25.0), (45.0, 60.0)]),
        ],
    ),
}

MANIFEST_FIELDS = (
    "event",
    "trigger",
    "episode",
    "source_interval_s",
    "background_intervals_s",
    "ra_best_deg",
    "dec_best_deg",
    "stat_error_68_deg",
    "energy_range_keV",
    "method",
    "gdt_fermi_version",
    "input_file",
    "input_sha256",
    "map_file",
    "map_bytes",
    "map_sha256",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_episode_localization(
    trigdat: Trigdat,
    source_interval: tuple[float, float],
    background_intervals: list[tuple[float, float]],
    label: str = "",
):
    """Run legacy_DoL on float count rates (counts/s) for one episode interval.

    Despite legacy_DoL's docstring stating 'counts', deadtime_correct() divides
    by (1 - rate * deadtime_factor) and then multiplies by sduration, so inputs
    must be exposure-normalized count rates (counts/s).
    """
    source_rates = []
    source_exposures = []
    background_rates_list = []
    background_exposures = []
    for detector in trigdat._detectors:
        phaii = trigdat.to_phaii(detector, timescale=64)
        source_bin = phaii.data.integrate_time(*source_interval)
        source_rates.append(
            (source_bin.counts / source_bin.exposure).astype(np.float64)
        )
        source_exposures.append(float(np.mean(source_bin.exposure)))

        fitter = BackgroundFitter.from_phaii(
            phaii, Polynomial, time_ranges=background_intervals
        )
        fitter.fit(order=1)
        background_rates = fitter.interpolate_bins(
            phaii.data.tstart, phaii.data.tstop
        )
        background_bin = background_rates.integrate_time(*source_interval)
        background_rates_list.append(
            (background_bin.counts / background_bin.exposure).astype(np.float64)
        )
        background_exposures.append(float(np.mean(background_bin.exposure)))

    source_exposure = float(np.mean(source_exposures))
    background_exposure = float(np.mean(background_exposures))
    if source_exposure <= 0.0 or background_exposure <= 0.0:
        raise RuntimeError(f"Non-positive exposure for {label}")

    energy_edges = np.concatenate([phaii.data.emin, [phaii.data.emax[-1]]])
    channel_range = [
        np.digitize(energy, energy_edges, right=True) - 1
        for energy in LOCALIZATION_ENERGY_RANGE
    ]

    center_time = trigdat.trigtime + 0.5 * sum(source_interval)
    frame = trigdat.poshist.at(Time(center_time, format="fermi"))
    spacecraft_position = frame.obsgeoloc.xyz.to_value("km")
    quaternion = frame.quaternion.scalar_last
    header = trigdat.headers["PRIMARY"]

    dol = legacy_DoL()
    localization = dol.eval(
        channel_range,
        np.asarray(source_rates, dtype=np.float64),
        np.asarray(background_rates_list, dtype=np.float64),
        source_exposure,
        background_exposure,
        spacecraft_position,
        quaternion,
        energy_edges,
        float(header["RA_OBJ"]),
        float(header["DEC_OBJ"]),
        int(center_time),
        scat_opt=1,
    )
    healpix = dol.to_GbmHealPix(localization, frame)
    azimuth_deg = np.degrees(localization["best"]["az"])
    healpix = healpix.convolve(
        hitl_model,
        azimuth_deg,
        quaternion=healpix.quaternion,
        scpos=healpix.scpos,
    )
    healpix = healpix.remove_earth()
    probability_sum = float(np.sum(healpix.prob))
    if not np.isclose(probability_sum, 1.0, rtol=0.0, atol=1e-8):
        raise RuntimeError(
            f"Localization probability for {label} sums to {probability_sum}"
        )
    return localization, healpix


def localize_episode(
    event: str,
    trigger: str,
    episode_number: int,
    source_interval: tuple[float, float],
    background_intervals: list[tuple[float, float]],
    data_dir: Path,
    overwrite: bool,
) -> dict[str, str]:
    trigger_dir = data_dir / f"bn{trigger}"
    trigdat_files = sorted(trigger_dir.glob(f"glg_trigdat_all_bn{trigger}_v*.fit"))
    if len(trigdat_files) != 1:
        raise RuntimeError(
            f"Expected exactly one TRIGDAT file for {trigger}, found {trigdat_files}"
        )
    trigdat_path = trigdat_files[0]
    trigdat = Trigdat.open(trigdat_path)

    localization, healpix = compute_episode_localization(
        trigdat,
        source_interval,
        background_intervals,
        label=f"{event} episode {episode_number}",
    )

    filename = f"glg_healpix_dol_ep{episode_number}_bn{trigger}.fit"
    output_path = trigger_dir / filename
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing map: {output_path}")
    if output_path.exists():
        output_path.unlink()
    healpix.write(trigger_dir, filename=filename)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"DoL did not write the expected map: {output_path}")

    return {
        "event": event,
        "trigger": f"bn{trigger}",
        "episode": f"episode{episode_number}",
        "source_interval_s": json.dumps(source_interval),
        "background_intervals_s": json.dumps(background_intervals),
        "ra_best_deg": f"{np.degrees(localization['best']['ra']):.6f}",
        "dec_best_deg": f"{np.degrees(localization['best']['dec']):.6f}",
        "stat_error_68_deg": f"{localization['best']['err']:.6f}",
        "energy_range_keV": json.dumps(LOCALIZATION_ENERGY_RANGE),
        "method": "GDT-Fermi DoL; float count rates; scat_opt=1; HITL systematic; Earth masked",
        "gdt_fermi_version": version("astro-gdt-fermi"),
        "input_file": str(trigdat_path.relative_to(data_dir)),
        "input_sha256": sha256_file(trigdat_path),
        "map_file": str(output_path.relative_to(data_dir)),
        "map_bytes": str(output_path.stat().st_size),
        "map_sha256": sha256_file(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate two episode-specific GBM DoL maps for each benchmark GRB."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing episode maps and the episode_maps.csv manifest.",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Catalogue data directory not found: {data_dir}")

    manifest_path = data_dir / "episode_maps.csv"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")

    rows = []
    for event, (trigger, episodes) in EPISODES.items():
        for episode_number, (source_interval, background_intervals) in enumerate(
            episodes, start=1
        ):
            row = localize_episode(
                event,
                trigger,
                episode_number,
                source_interval,
                background_intervals,
                data_dir,
                args.overwrite,
            )
            rows.append(row)
            print(
                f"{event} episode{episode_number}: "
                f"RA={row['ra_best_deg']} deg, Dec={row['dec_best_deg']} deg"
            )

    with manifest_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
