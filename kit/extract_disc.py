#!/usr/bin/env python3
"""Extract files from a raw MODE2/2352 PlayStation disc image.

Reads the ISO9660 file system on the data track of a .bin (single merged
file or a split "Track 01" file) and writes every file under the output
directory. Form 1 files are written as plain 2048-byte-sector data. Files
flagged as Form 2 / interleaved (STR video, XA audio) are written as raw
2336-byte sectors (subheader + payload) so no data is lost. Entries that
point at CD-DA audio tracks are listed but skipped.

Usage: extract_disc.py <image.bin> <out_dir> [--verify-sha1 HEX --track-sectors N]
"""
import argparse
import hashlib
import struct
import sys
from pathlib import Path

RAW = 2352
HDR = 24  # sync(12) + header(4) + XA subheader(8)


class Disc:
    def __init__(self, path):
        self.f = open(path, "rb")

    def raw(self, lba):
        self.f.seek(lba * RAW)
        return self.f.read(RAW)

    def form1(self, lba, count=1):
        return b"".join(self.raw(lba + i)[HDR : HDR + 2048] for i in range(count))


def parse_dir(disc, lba, size, path=""):
    data = disc.form1(lba, (size + 2047) // 2048)
    pos = 0
    while pos < size:
        rec_len = data[pos]
        if rec_len == 0:  # records never straddle sectors
            pos = (pos // 2048 + 1) * 2048
            continue
        rec = data[pos : pos + rec_len]
        extent, length = struct.unpack_from("<I", rec, 2)[0], struct.unpack_from("<I", rec, 10)[0]
        flags = rec[25]
        name_len = rec[32]
        name = rec[33 : 33 + name_len]
        pos += rec_len
        if name in (b"\x00", b"\x01"):
            continue
        name = name.decode("ascii").split(";")[0]
        su = rec[33 + name_len + (1 - name_len % 2) :]
        xa_attr = struct.unpack_from(">H", su, 4)[0] if len(su) >= 8 and su[6:8] == b"XA" else 0
        full = f"{path}/{name}" if path else name
        if flags & 2:
            yield from parse_dir(disc, extent, length, full)
        else:
            yield full, extent, length, xa_attr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("out_dir")
    ap.add_argument("--verify-sha1", help="expected SHA-1 of the data track")
    ap.add_argument("--track-sectors", type=int, help="data track length in sectors (for --verify-sha1)")
    args = ap.parse_args()

    if args.verify_sha1:
        if not args.track_sectors:
            sys.exit("--verify-sha1 needs --track-sectors")
        h = hashlib.sha1()
        with open(args.image, "rb") as f:
            left = args.track_sectors * RAW
            while left:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                h.update(chunk)
                left -= len(chunk)
        if h.hexdigest() != args.verify_sha1.lower():
            sys.exit(f"data track SHA-1 mismatch: got {h.hexdigest()}")
        print(f"data track SHA-1 OK ({h.hexdigest()})")

    disc = Disc(args.image)
    pvd = disc.form1(16)
    if pvd[1:6] != b"CD001":
        sys.exit("no ISO9660 primary volume descriptor at sector 16")
    root = pvd[156 : 156 + 34]
    root_lba, root_len = struct.unpack_from("<I", root, 2)[0], struct.unpack_from("<I", root, 10)[0]

    out = Path(args.out_dir)
    for path, lba, length, xa_attr in parse_dir(disc, root_lba, root_len):
        if xa_attr & 0x4000:  # CD-DA track exposed as a file; not data
            print(f"{lba:7d}  {length:10d}  {'cdda':8s}  {path} (skipped)")
            continue
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        sectors = (length + 2047) // 2048
        if xa_attr & 0x3000:  # Form 2 or interleaved
            dest.write_bytes(b"".join(disc.raw(lba + i)[16:] for i in range(sectors)))
            kind = "raw-2336"
        else:
            dest.write_bytes(disc.form1(lba, sectors)[:length])
            kind = "form1"
        print(f"{lba:7d}  {length:10d}  {kind:8s}  {path}")


if __name__ == "__main__":
    main()
