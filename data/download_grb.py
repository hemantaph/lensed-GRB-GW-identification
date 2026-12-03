'''Download helpers for GRB sky maps (bulk already on disk) and on-demand light curves.'''

from __future__ import annotations

import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATA_ROOT = Path(__file__).resolve().parent
HEASARC_TRIGGERS = "https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/triggers"
TTE_DETECTORS = [
    "n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "na", "nb", "b0", "b1",
]
USER_AGENT = "grblens-download_grb/1.0"

_BN_RE = re.compile(r"(?:bn)?(\d{9})", re.I)
_GRB_RE = re.compile(r"GRB\s*(\d{6}[A-Z]?)", re.I)


def _http_get(url: str, timeout: float = 120) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _year_from_bn(bn: str) -> str:
    yy = int(bn[2:4]) if bn.startswith("bn") else int(bn[0:2])
    digits = bn[2:] if bn.startswith("bn") else bn
    yy = int(digits[0:2])
    return str(2000 + yy)


def normalize_bn(trigger: str) -> str:
    '''Return bnYYMMDDFFF from bn..., GRB YYMMDDFFF-like names, or 9-digit ids.'''
    s = trigger.strip()
    m = _BN_RE.search(s.replace(" ", ""))
    if not m:
        raise ValueError(f"Cannot parse Fermi GBM trigger id from {trigger!r}")
    return f"bn{m.group(1)}"


def resolve_fermi_bn(grb_or_bn: str, catalog_csv: Path | None = None) -> str:
    '''Map a GRB name or bn string to bnYYMMDDFFF.

    Accepts e.g. 'bn250702581', '250702581', 'GRB250702B' (via local event
    folders / trigger index / fermigbrst NAME like GRB250702581).
    '''
    s = grb_or_bn.strip()
    # Direct bn
    if re.fullmatch(r"(?i)bn?\d{9}", s.replace(" ", "")):
        return normalize_bn(s)

    # Known local event folders: GRB250702B_bn250702581
    for p in (DATA_ROOT / "fermi_gbm").glob(f"*{s}*"):
        m = re.search(r"(bn\d{9})", p.name)
        if m:
            return m.group(1)

    # fermigbrst names are often GRBYYMMDDFFF (fraction of day)
    cat = catalog_csv or (DATA_ROOT / "fermi_gbm" / "catalogs" / "fermi_gbm_trigger_times.csv")
    if cat.exists():
        import csv

        key = s.upper().replace(" ", "")
        with cat.open() as f:
            for row in csv.DictReader(f):
                name = (row.get("NAME") or "").strip().upper().replace(" ", "")
                if name == key or name.startswith(key) or key in name:
                    # NAME like GRB120403857 -> bn120403857
                    m = re.search(r"(\d{9})", name)
                    if m:
                        return f"bn{m.group(1)}"

    # Index by GRB letter name is ambiguous without GCN; try trigger index partial
    raise ValueError(
        f"Could not resolve {grb_or_bn!r} to a Fermi bn id. "
        "Pass bnYYMMDDFFF (e.g. bn250702581) or a fermigbrst NAME."
    )


def download_fermi_light_curve(
    grb_or_bn: str,
    *,
    product: str = "tte",
    detectors: list[str] | None = None,
    outdir: str | Path | None = None,
    overwrite: bool = False,
) -> list[Path]:
    '''Download a specific Fermi/GBM light curve on demand.

    Parameters
    ----------
    grb_or_bn
        Trigger id (`bn250702581`) or resolvable GRB name.
    product
        ``'tte'`` (photon event lists; needed for custom binning) or
        ``'quicklook'`` (pre-made LC GIFs/PDFs only).
    detectors
        For ``tte``, subset of {n0..n9,na,nb,b0,b1}. Default: all 14.
    outdir
        Destination directory. Default:
        ``data/fermi_gbm/lightcurves/<bn>/``.
    overwrite
        Re-download even if files exist.

    Returns
    -------
    list[Path]
        Paths of files downloaded or already present.
    '''
    bn = resolve_fermi_bn(grb_or_bn)
    year = _year_from_bn(bn)
    out = Path(outdir) if outdir else (DATA_ROOT / "fermi_gbm" / "lightcurves" / bn)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if product == "tte":
        dets = detectors or list(TTE_DETECTORS)
        for det in dets:
            # Prefer v00; try a couple of versions
            dest = out / f"glg_tte_{det}_{bn}_v00.fit"
            if dest.exists() and dest.stat().st_size > 0 and not overwrite:
                saved.append(dest)
                continue
            ok = False
            for ver in ("v00", "v01", "v02"):
                url = f"{HEASARC_TRIGGERS}/{year}/{bn}/current/glg_tte_{det}_{bn}_{ver}.fit"
                try:
                    data = _http_get(url)
                except HTTPError as e:
                    if e.code == 404:
                        continue
                    raise
                dest = out / f"glg_tte_{det}_{bn}_{ver}.fit"
                dest.write_bytes(data)
                saved.append(dest)
                ok = True
                break
            if not ok:
                raise FileNotFoundError(f"No TTE for {bn} detector {det}")
        return saved

    if product == "quicklook":
        # List directory then fetch LC products
        listing = _http_get(f"{HEASARC_TRIGGERS}/{year}/{bn}/quicklook/").decode(
            "utf-8", "replace"
        )
        files = sorted(
            set(
                re.findall(
                    rf'href="(glg_lc_[A-Za-z0-9._-]*{bn}\.(?:gif|pdf|png))"', listing
                )
            )
        )
        if not files:
            raise FileNotFoundError(f"No quicklook light curves for {bn}")
        for name in files:
            dest = out / name
            if dest.exists() and dest.stat().st_size > 0 and not overwrite:
                saved.append(dest)
                continue
            dest.write_bytes(_http_get(f"{HEASARC_TRIGGERS}/{year}/{bn}/quicklook/{name}"))
            saved.append(dest)
        return saved

    raise ValueError("product must be 'tte' or 'quicklook'")


def download_light_curve(grb_or_bn: str, instrument: str = "fermi_gbm", **kwargs) -> list[Path]:
    '''Download a specific GRB light curve for the requested instrument.

    Currently implemented for ``instrument='fermi_gbm'`` (TTE or quicklook).
    Swift/BAT GUANO event dumps are not uniformly public; use catalog
    light-curve products via the Swift BAT GRB catalog pages when needed.
    '''
    inst = instrument.lower().replace("-", "_")
    if inst in {"fermi", "fermi_gbm", "gbm"}:
        return download_fermi_light_curve(grb_or_bn, **kwargs)
    raise NotImplementedError(
        f"On-demand light curves for instrument={instrument!r} are not implemented yet"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download a specific GRB light curve")
    p.add_argument("grb_or_bn", help="e.g. bn250702581 or GRB250702B")
    p.add_argument("--instrument", default="fermi_gbm")
    p.add_argument("--product", choices=["tte", "quicklook"], default="tte")
    p.add_argument("--detectors", nargs="*", default=None)
    p.add_argument("--outdir", default=None)
    args = p.parse_args()
    paths = download_light_curve(
        args.grb_or_bn,
        instrument=args.instrument,
        product=args.product,
        detectors=args.detectors,
        outdir=args.outdir,
    )
    for path in paths:
        print(path)
