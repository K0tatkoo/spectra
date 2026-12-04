"""Fetches only MUSDB18-HQ's test set (50 songs) out of its 21 GB zip on Zenodo, by byte ranges.

MUSDB18-HQ is the field's benchmark for music separation (Rafii et al., Zenodo record 3338373). Its licence
is non-commercial research: the owner chose to use it to measure SpectraGate (2026-12-04), never to train on
it. Only the test songs are needed, and the desktop's C: had no room for the whole zip, so this reads the
zip's central directory and then each test member's bytes through HTTP Range requests (Zenodo answers 206),
in large blocks. Python's zipfile checks every member's CRC-32 as it extracts.

    python tools/fetch_musdb_test.py --out C:/musdb18hq

Writes <out>/test/<song>/{mixture,vocals,drums,bass,other}.wav. Run again to resume: complete files are kept.
"""

from __future__ import annotations

import argparse
import io
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"
BLOCK = 32 * 1024 * 1024


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, fetched in BLOCK-sized ranges, the last block cached."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "spectra-bench"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.block_start = -1
        self.block = b""
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}",
                                                                "User-Agent": "spectra-bench"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == end - start:
                    self.fetched += len(data)
                    return data
            except Exception as e:  # noqa: BLE001
                print(f"  range {start}-{end}: {e}, retrying", flush=True)
            time.sleep(min(60, 2 ** attempt))
        raise SystemExit(f"could not fetch bytes {start}-{end}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            start = self.pos - self.pos % BLOCK
            if start != self.block_start:
                self.block = self._get(start, min(self.size, start + BLOCK))
                self.block_start = start
            off = self.pos - start
            take = min(n, len(self.block) - off)
            out += self.block[off:off + take]
            self.pos += take
            n -= take
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    remote = RangeFile(URL)
    print(f"zip: {remote.size / 1e9:.2f} GB", flush=True)
    zf = zipfile.ZipFile(remote)
    members = [m for m in zf.infolist() if m.filename.startswith("test/") and m.filename.endswith(".wav")]
    songs = sorted({m.filename.split("/")[1] for m in members})
    total = sum(m.file_size for m in members)
    print(f"test set: {len(songs)} songs, {len(members)} files, {total / 1e9:.2f} GB", flush=True)
    t0 = time.time()
    for i, m in enumerate(sorted(members, key=lambda m: m.header_offset)):
        dest = args.out / m.filename
        if dest.exists() and dest.stat().st_size == m.file_size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with zf.open(m) as src, open(part, "wb") as dst:  # zipfile checks the CRC-32 at the end
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        part.replace(dest)
        mb = remote.fetched / 1e6
        print(f"  {i + 1}/{len(members)} {m.filename} ({mb:.0f} MB fetched, {mb / max(time.time() - t0, 1):.1f} MB/s)",
              flush=True)
    print(f"done: {len(songs)} songs in {args.out / 'test'}", flush=True)


if __name__ == "__main__":
    main()
