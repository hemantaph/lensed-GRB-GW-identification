#!/usr/bin/env python3
"""Download Fermi/GBM HEALPix (and locprob) skymaps where they exist.

GBM published HEALPix localizations widely from ~2018. Older triggers usually
have no healpix; sky position then comes from the burst catalog.

Resumable. Builds all_triggers_index.csv with arrival times for every trigger.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HEASARC = "https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/triggers"
BN_RE = re.compile(r"href=\"(bn\d+)/\"")
HREF_RE = re.compile(r'href="([^"]+)"')
USER_AGENT = "grblens-skymap-downloader/1.2"
LOC_RE = re.compile(r"^glg_(healpix|locprob)_all_bn\d+.*\.(fit|fits)$", re.I)


def http_get(url: str, timeout: float = 90) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_exists(url: str, timeout: float = 30) -> bool:
    try:
        req = Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def list_years() -> list[str]:
    html = http_get(f"{HEASARC}/").decode("utf-8", "replace")
    return sorted(re.findall(r'href="(20\d{2})/"', html))


def list_triggers(year: str) -> list[str]:
    html = http_get(f"{HEASARC}/{year}/").decode("utf-8", "replace")
    return sorted(set(BN_RE.findall(html)))


def bn_to_utc(bn: str) -> str:
    m = re.fullmatch(r"bn(\d{2})(\d{2})(\d{2})(\d{3})", bn)
    if not m:
        return ""
    yy, mo, dd, frac = map(int, m.groups())
    try:
        day = datetime(2000 + yy, mo, dd, tzinfo=timezone.utc)
    except ValueError:
        return ""
    return (day + timedelta(days=frac / 1000.0)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def candidate_urls(year: str, bn: str) -> list[tuple[str, str, str]]:
    """(kind, filename, url) candidates, preferred first."""
    out: list[tuple[str, str, str]] = []
    # quicklook unversioned (common)
    for kind in ("healpix", "locprob"):
        name = f"glg_{kind}_all_{bn}.fit"
        out.append((kind, name, f"{HEASARC}/{year}/{bn}/quicklook/{name}"))
    # current versioned
    for kind in ("healpix", "locprob"):
        for ver in ("v02", "v01", "v00"):
            name = f"glg_{kind}_all_{bn}_{ver}.fit"
            out.append((kind, name, f"{HEASARC}/{year}/{bn}/current/{name}"))
    return out


def list_loc_files(year: str, bn: str) -> list[tuple[str, str, str]]:
    """Fallback: parse directory listings. Returns [(kind, filename, url)]."""
    found: dict[str, tuple[str, str, str]] = {}
    for sub in ("quicklook", "current"):
        page = f"{HEASARC}/{year}/{bn}/{sub}/"
        try:
            html = http_get(page, timeout=60).decode("utf-8", "replace")
        except Exception:
            continue
        for href in HREF_RE.findall(html):
            name = href.split("/")[-1]
            if not LOC_RE.match(name):
                continue
            kind = "healpix" if "healpix" in name else "locprob"
            url = f"{HEASARC}/{year}/{bn}/{sub}/{name}"
            # Prefer current + longer name
            score = (0 if sub == "current" else 1, -len(name))
            prev = found.get(kind)
            if prev is None or score < prev[0]:
                found[kind] = (score, name, url)
    return [(kind, name, url) for kind, (_, name, url) in found.items()]


def download_file(url: str, dest: Path) -> None:
    data = http_get(url, timeout=180)
    if len(data) < 500 or not data.startswith(b"SIMPLE"):
        raise ValueError(f"bad payload {url} bytes={len(data)}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def process_trigger(year: str, bn: str, out_dir: Path) -> tuple[str, str, list[str]]:
    """Returns (bn, status, saved_relpaths)."""
    # Already have healpix locally?
    existing = list((out_dir / year).glob(f"glg_healpix_all_{bn}*.fit")) if (out_dir / year).exists() else []
    existing_lp = list((out_dir / year).glob(f"glg_locprob_all_{bn}*.fit")) if (out_dir / year).exists() else []
    if existing and existing_lp:
        rels = [f"skymaps/{year}/{p.name}" for p in existing + existing_lp]
        return bn, "skip", rels

    saved: list[str] = []
    got_kind: set[str] = set()

    # Fast path: try known URL patterns (GET; 404 is cheap enough vs listing)
    for kind, name, url in candidate_urls(year, bn):
        if kind in got_kind:
            continue
        dest = out_dir / year / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            saved.append(f"skymaps/{year}/{name}")
            got_kind.add(kind)
            continue
        try:
            download_file(url, dest)
            saved.append(f"skymaps/{year}/{name}")
            got_kind.add(kind)
        except HTTPError as e:
            if e.code != 404:
                return bn, f"fail:{name}:HTTP {e.code}", saved
            continue
        except Exception:
            continue

    # If nothing found, try directory listing once
    if not got_kind:
        try:
            listed = list_loc_files(year, bn)
        except Exception as e:
            return bn, f"list_fail:{e}", saved
        if not listed:
            return bn, "none", saved
        for kind, name, url in listed:
            dest = out_dir / year / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.stat().st_size > 0:
                saved.append(f"skymaps/{year}/{name}")
                got_kind.add(kind)
                continue
            try:
                download_file(url, dest)
                saved.append(f"skymaps/{year}/{name}")
                got_kind.add(kind)
            except Exception as e:
                return bn, f"fail:{name}:{e}", saved

    if not got_kind:
        return bn, "none", saved
    return bn, "ok" if "healpix" in " ".join(saved) or got_kind else "ok", saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/fermi_gbm/skymaps"))
    ap.add_argument(
        "--index",
        type=Path,
        default=Path("data/fermi_gbm/catalogs/all_triggers_index.csv"),
    )
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--min-year", type=int, default=2018)
    ap.add_argument("--progress-every", type=int, default=50)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.index.parent.mkdir(parents=True, exist_ok=True)

    years = args.years or list_years()
    print(f"YEARS {years}", flush=True)

    all_jobs: list[tuple[str, str]] = []
    dl_jobs: list[tuple[str, str]] = []
    for year in years:
        bns = list_triggers(year)
        print(f"LISTED {year} {len(bns)}", flush=True)
        for bn in bns:
            all_jobs.append((year, bn))
            if int(year) >= args.min_year:
                dl_jobs.append((year, bn))

    index_rows = {
        bn: {
            "year": year,
            "bn": bn,
            "trigger_time_utc_approx": bn_to_utc(bn),
            "healpix_path": "",
            "locprob_path": "",
            "status": "pending",
        }
        for year, bn in all_jobs
    }

    def write_index() -> None:
        with args.index.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "year",
                    "bn",
                    "trigger_time_utc_approx",
                    "healpix_path",
                    "locprob_path",
                    "status",
                ],
            )
            w.writeheader()
            for year, bn in all_jobs:
                w.writerow(index_rows[bn])

    write_index()
    print(
        f"INDEX {args.index} triggers={len(all_jobs)} to_download={len(dl_jobs)}",
        flush=True,
    )
    print(f"DOWNLOAD start n={len(dl_jobs)} workers={args.workers}", flush=True)

    ok = none = skip = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(process_trigger, y, bn, args.out): (y, bn) for y, bn in dl_jobs
        }
        done = 0
        for fut in as_completed(futs):
            bn, status, saved = fut.result()
            done += 1
            row = index_rows[bn]
            row["status"] = status
            for rel in saved:
                if "healpix" in Path(rel).name:
                    row["healpix_path"] = rel
                elif "locprob" in Path(rel).name:
                    row["locprob_path"] = rel
            if status == "ok":
                ok += 1
            elif status == "none":
                none += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                if fail <= 50 or fail % 100 == 0:
                    print(f"FAIL {bn} {status}", flush=True)
            if done % args.progress_every == 0 or done == len(dl_jobs):
                write_index()
                rate = done / max(time.time() - t0, 1e-6)
                eta = (len(dl_jobs) - done) / max(rate, 1e-6)
                print(
                    f"PROGRESS {done}/{len(dl_jobs)} ok={ok} skip={skip} none={none} "
                    f"fail={fail} {rate:.2f}/s eta_min={eta/60:.1f}",
                    flush=True,
                )

    for year, bn in all_jobs:
        if index_rows[bn]["status"] == "pending":
            index_rows[bn]["status"] = "skipped_year"
    write_index()

    print(
        f"DONE ok={ok} skip={skip} none={none} fail={fail} elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
