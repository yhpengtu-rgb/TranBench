#!/usr/bin/env python3
"""Fetch the reference data used by the Fig. 2 reproduction.

Two independent sources are handled:

1. **Nature Source Data (works).**  The article ships "Source Data Fig. 2" as an
   XLSX workbook that contains, among others, ``pmf_desres_*`` (the DESRES
   free-energy landscapes) and ``pmf_gencompas_*`` (the Gen-COMPAS landscapes)
   on the three CV pairs, the committor projections, and the two pathways.
   This script downloads that workbook and unpacks every embedded dataset into
   ``data/fig2_source_data/`` (sheets B, C, D, E), which is what the panel
   scripts read.

2. **DESRES Anton trajectories (currently unavailable).**  The paper's reference
   is the 208 us Trp-cage trajectory of Lindorff-Larsen et al., *Science* 334,
   517 (2011), originally distributed from
   ``https://www.deshawresearch.com/downloads/download_trajectory_folding.cgi/``.
   As of this writing every historical endpoint redirects to the generic
   resources page or returns HTTP 404, and the release is not mirrored anywhere
   reachable.  ``--try-desres`` re-probes those endpoints and reports the
   result; nothing is downloaded while they remain offline.

Usage:
    python scripts/fig2/download_fig2_source_data.py            # Source Data only
    python scripts/fig2/download_fig2_source_data.py --try-desres
    python scripts/fig2/download_fig2_source_data.py --force
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEST = os.path.join(HERE, "data")

ARTICLE_DOI = "10.1038/s41586-026-11025-1"
SOURCE_DATA_URL = (
    "https://media.springernature.com/original/springer-static/esm/"
    "art%3A10.1038%2Fs41586-026-11025-1/MediaObjects/"
    "41586_2026_11025_MOESM4_ESM.xlsx"
)
SOURCE_DATA_FILENAME = "41586_2026_11025_MOESM4_ESM.xlsx"

#: historical D. E. Shaw Research endpoints for the fast-folding trajectories
DESRES_CANDIDATES = (
    "https://www.deshawresearch.com/downloads/download_trajectory_folding.cgi/",
    "https://www.deshawresearch.com/downloads/download_trajectory_fastfolding.cgi/",
    "https://www.deshawresearch.com/resources_simulations_folding.html",
    "https://www.deshawresearch.com/resources_simulations.html",
)

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

USER_AGENT = "Mozilla/5.0 (compatible; Gen-COMPAS-fig2/1.0)"


def http_probe(url: str, timeout: int = 30):
    """Return ``(status, final_url)`` for ``url``, following redirects.

    ``status`` is 0 when the host is unreachable.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.geturl()
    except urllib.error.HTTPError as error:
        return error.code, url
    except Exception as error:  # noqa: BLE001 - report anything as unavailable
        print(f"    {url}  ->  {type(error).__name__}: {error}")
        return 0, url


def download(url: str, destination: str) -> None:
    print(f"[download] {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=600) as response, open(destination, "wb") as handle:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
    print(f"[download] wrote {destination} ({os.path.getsize(destination)} bytes)")


# --------------------------------------------------------------------------
# XLSX -> CSV (standard library only; Source Data workbooks are small)
# --------------------------------------------------------------------------

def _cell_value(cell) -> str | None:
    inline = cell.find(_MAIN + "is")
    if inline is not None:
        return "".join(node.text or "" for node in inline.iter(_MAIN + "t"))
    value = cell.find(_MAIN + "v")
    return value.text if value is not None else None


def _sheet_rows(archive: zipfile.ZipFile, path: str) -> list:
    root = ET.fromstring(archive.read(path))
    rows = []
    for row in root.iter(_MAIN + "row"):
        rows.append([_cell_value(cell) for cell in row])
        if len(rows) % 20000 == 0:
            print(f"    parsed {len(rows)} spreadsheet rows", flush=True)
    return rows


def extract_source_data(workbook_path: str, destination: str) -> int:
    """Split every "Dataset: <name>.csv" block of the workbook into a CSV."""
    with zipfile.ZipFile(workbook_path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): rel.get("Target") for rel in relationships}

        written = 0
        for sheet in workbook.iter(_MAIN + "sheet"):
            name = sheet.get("name")
            target = targets[sheet.get(_REL, "")]
            if not target:
                continue
            path = "xl/" + target.lstrip("/").replace("xl/", "")
            rows = _sheet_rows(archive, path)
            print(f"[sheet {name}] {len(rows)} rows")

            starts = [(index, row[0][len("Dataset:"):].strip())
                      for index, row in enumerate(rows)
                      if row and isinstance(row[0], str) and row[0].startswith("Dataset:")]
            starts.append((len(rows), None))
            for position in range(len(starts) - 1):
                begin, filename = starts[position]
                end = starts[position + 1][0]
                header = rows[begin + 1]
                columns = [column for column in header if column]
                body = [row for row in rows[begin + 2:end] if row and row[0] not in (None, "")]
                sheet_dir = os.path.join(destination, "fig2_source_data", name)
                os.makedirs(sheet_dir, exist_ok=True)
                out_path = os.path.join(sheet_dir, filename)
                with open(out_path, "w", encoding="utf-8") as handle:
                    handle.write(",".join(columns) + "\n")
                    for row in body:
                        handle.write(",".join(cell if cell is not None else "" for cell in row) + "\n")
                print(f"  -> {os.path.relpath(out_path, destination)}  ({len(body)} rows, "
                      f"{len(columns)} columns)")
                written += 1
    return written


def try_desres() -> bool:
    """Probe the historical DESRES endpoints; report whether any serves data."""
    print("[desres] probing the D. E. Shaw Research fast-folding endpoints")
    serving = []
    for url in DESRES_CANDIDATES:
        status, final_url = http_probe(url)
        redirected = final_url.rstrip("/") != url.rstrip("/")
        print(f"    {status if status else 'unreachable':>4}  {url}"
              + (f"   -> {final_url}" if redirected else ""))
        if status == 200 and not redirected:
            serving.append(url)

    if serving:
        print("[desres] an endpoint served a dedicated page; check in a browser whether the "
              "208 us Trp-cage trajectory is downloadable again:")
        for url in serving:
            print(f"         {url}")
        print("[desres] the historical release required accepting DESRES terms, so this script "
              "deliberately does not auto-download it.")
        return True
    print("[desres] no endpoint serves the fast-folding trajectories any more (every candidate "
          "is 404 or redirects to the generic resources page).\n"
          "         The DESRES reference landscape used by Fig. 2C is therefore taken from the\n"
          "         paper Source Data (pmf_desres_*, see data/fig2_source_data/C).")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=DEFAULT_DEST, help="destination directory")
    parser.add_argument("--url", default=SOURCE_DATA_URL, help="Source Data workbook URL")
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    parser.add_argument("--try-desres", action="store_true",
                        help="also probe the historical DESRES trajectory endpoints")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    workbook = os.path.join(args.dest, SOURCE_DATA_FILENAME)

    if args.force or not os.path.isfile(workbook):
        download(args.url, workbook)
    else:
        print(f"[skip] already downloaded: {workbook}")

    marker = os.path.join(args.dest, "fig2_source_data", "C",
                          "pmf_desres_rmsd_ca_end_to_end.csv")
    if args.force or not os.path.isfile(marker):
        written = extract_source_data(workbook, args.dest)
        print(f"[ok] extracted {written} datasets from the Source Data workbook")
    else:
        print(f"[skip] Source Data already extracted (found {os.path.relpath(marker, args.dest)})")

    if args.try_desres and not try_desres():
        print("[note] DESRES trajectory download is not possible right now; the DESRES "
              "reference landscape from the paper Source Data is used instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
