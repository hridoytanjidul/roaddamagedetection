"""
Step 1 — Download only the RDD2022 country subsets this project uses.

Why this script exists
----------------------
figshare hosts RDD2022 as ONE 13.26 GB zip. Inside it are seven country zips
stored *without compression*, so each country zip is one continuous block of
bytes inside the big file. HTTP "Range" requests let us download exactly those
blocks, about 2.5 GB for the five default countries instead of 13.26 GB.

For every country the script:
  1. reads the big zip's index (a few small range requests),
  2. downloads that country's block (resumable if interrupted),
  3. verifies it with the CRC-32 checksum stored in the zip index,
  4. extracts ONLY train/images and train/annotations/xmls.
     (RDD2022 test folders contain images without labels, so they are useless
     for measuring accuracy and are skipped.)

Usage (from the project root, with the venv active)
-----
    python -m src.data_prep.download --list
    python -m src.data_prep.download                       # default 5 countries
    python -m src.data_prep.download --countries Japan India
"""
from __future__ import annotations

import argparse
import io
import json
import re
import struct
import sys
import time
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import (ALL_COUNTRIES, DEFAULT_COUNTRIES, FIGSHARE_ARTICLE_ID,
                        FIGSHARE_ZIP_URL, RDD_RAW_DIR)

CHUNK = 1 << 20          # 1 MiB streaming chunk
MAX_RETRIES = 8
TIMEOUT = 60             # seconds per HTTP request

# Inside each country zip we keep only labelled training data.
KEEP_MEMBER = re.compile(
    r"(?:^|/)train/(images|annotations/xmls)/[^/]+\.(jpg|jpeg|png|xml)$", re.IGNORECASE
)


# --------------------------------------------------------------------------
# A read-only, seekable "file" backed by HTTP range requests, so Python's
# zipfile module can read the remote zip's index without downloading it.
# --------------------------------------------------------------------------
class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session):
        self.url, self.session, self.pos = url, session, 0
        r = self._get(0, 0)
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def _get(self, start: int, end: int) -> requests.Response:
        for attempt in range(MAX_RETRIES):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                     timeout=TIMEOUT)
                if r.status_code == 206:
                    return r
                raise IOError(f"expected HTTP 206, got {r.status_code}")
            except (requests.RequestException, IOError) as exc:
                wait = 2 ** attempt
                print(f"  range request failed ({exc}); retrying in {wait}s", file=sys.stderr)
                time.sleep(wait)
        raise IOError(f"giving up on bytes {start}-{end}")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        data = self._get(self.pos, end).content
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)

    def read_at(self, start: int, length: int) -> bytes:
        return self._get(start, start + length - 1).content


def list_country_zips(session: requests.Session) -> tuple[HTTPRangeFile, dict[str, zipfile.ZipInfo]]:
    """Read the outer zip's central directory and return {country: ZipInfo}."""
    remote = HTTPRangeFile(FIGSHARE_ZIP_URL, session)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=8 << 20)) as outer:
        members = {Path(i.filename).stem: i for i in outer.infolist()
                   if i.filename.lower().endswith(".zip")}
    return remote, members


def data_start(remote: HTTPRangeFile, info: zipfile.ZipInfo) -> int:
    """Byte offset where a stored member's data begins (after its local header)."""
    header = remote.read_at(info.header_offset, 30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return info.header_offset + 30 + name_len + extra_len


def download_block(session, start: int, length: int, dest: Path, label: str) -> None:
    """Download bytes [start, start+length) to dest, resuming from dest.part."""
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    if done > length:                       # corrupt leftover: start again
        part.unlink()
        done = 0
    with tqdm(total=length, initial=done, unit="B", unit_scale=True, desc=label) as bar:
        attempts = 0
        while done < length:
            try:
                r = session.get(FIGSHARE_ZIP_URL, stream=True, timeout=TIMEOUT,
                                headers={"Range": f"bytes={start + done}-{start + length - 1}"})
                if r.status_code != 206:
                    raise IOError(f"expected HTTP 206, got {r.status_code}")
                with open(part, "ab") as fh:
                    for chunk in r.iter_content(CHUNK):
                        fh.write(chunk)
                        done += len(chunk)
                        bar.update(len(chunk))
                attempts = 0
            except (requests.RequestException, IOError) as exc:
                attempts += 1
                if attempts > MAX_RETRIES:
                    raise
                wait = min(2 ** attempts, 60)
                tqdm.write(f"  connection problem ({exc}); resuming in {wait}s")
                time.sleep(wait)
    part.rename(dest)


def crc32_of(path: Path) -> int:
    crc = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK * 8):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def extract_train(country_zip: Path, out_root: Path, country: str) -> dict:
    """Extract labelled train files. Members are written by *basename only*,
    so a malicious path inside the zip (e.g. '../../x') cannot escape out_root."""
    counts = {"images": 0, "xmls": 0, "skipped": 0}
    img_dir = out_root / country / "train" / "images"
    xml_dir = out_root / country / "train" / "annotations" / "xmls"
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(country_zip) as zf:
        for info in tqdm(zf.infolist(), desc=f"extract {country}", unit="file"):
            if info.is_dir():
                continue
            if not KEEP_MEMBER.search(info.filename):
                counts["skipped"] += 1
                continue
            name = Path(info.filename).name
            is_xml = name.lower().endswith(".xml")
            target = (xml_dir if is_xml else img_dir) / name
            if not (target.exists() and target.stat().st_size == info.file_size):
                with zf.open(info) as src, open(target, "wb") as dst:
                    while chunk := src.read(CHUNK):
                        dst.write(chunk)
            counts["xmls" if is_xml else "images"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--countries", nargs="+", default=DEFAULT_COUNTRIES, choices=ALL_COUNTRIES)
    ap.add_argument("--out", type=Path, default=RDD_RAW_DIR)
    ap.add_argument("--list", action="store_true", help="only list the country zips and sizes")
    ap.add_argument("--delete-zips", action="store_true",
                    help="delete each country zip after successful extraction")
    args = ap.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "rdd-fyp-downloader/1.0"
    print("Reading RDD2022 zip index from figshare ...")
    remote, members = list_country_zips(session)
    print(f"Remote archive: {remote.size / 1e9:.2f} GB, {len(members)} country zips")
    for c, i in sorted(members.items()):
        mark = "*" if c in args.countries else " "
        print(f"  {mark} {c:16s} {i.compress_size / 1e6:9.1f} MB")
    if args.list:
        return

    missing = [c for c in args.countries if c not in members]
    if missing:
        sys.exit(f"Not found in archive: {missing}")

    zips_dir = args.out / "_zips"
    zips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for country in args.countries:
        info = members[country]
        if info.compress_type != zipfile.ZIP_STORED:
            sys.exit(f"{country}: inner zip is compressed; range download not possible")
        done_marker = args.out / country / ".extracted_ok"
        if done_marker.exists():
            print(f"{country}: already downloaded and extracted — skipping")
            continue

        dest = zips_dir / f"{country}.zip"
        if not (dest.exists() and dest.stat().st_size == info.file_size):
            start = data_start(remote, info)
            download_block(session, start, info.file_size, dest, country)

        print(f"{country}: verifying CRC-32 ...", end=" ", flush=True)
        crc = crc32_of(dest)
        if crc != info.CRC:
            dest.unlink()
            sys.exit(f"MISMATCH (got {crc:08x}, expected {info.CRC:08x}). "
                     f"Deleted {dest.name}; run the script again to re-download.")
        print("OK")

        counts = extract_train(dest, args.out, country)
        print(f"{country}: {counts['images']} images, {counts['xmls']} XML annotations")
        done_marker.write_text(json.dumps(counts))
        manifest[country] = {"zip_bytes": info.file_size, "crc32": f"{info.CRC:08x}", **counts,
                             "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        if args.delete_zips:
            dest.unlink()

    manifest["_source"] = {
        "dataset": "RDD2022 (CRDDC'2022)",
        "figshare_article": FIGSHARE_ARTICLE_ID,
        "doi": "10.6084/m9.figshare.21431547",
        "license_figshare": "CC BY 4.0",
        "license_github_readme": "CC BY-SA 4.0 (images) — follow this stricter licence",
        "citation": "D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, Y. Sekimoto, 'RDD2022: A "
                    "multi-national image dataset for automatic road damage detection', "
                    "Geoscience Data Journal, vol. 11, no. 4, pp. 846-862, 2024.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Done. Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
