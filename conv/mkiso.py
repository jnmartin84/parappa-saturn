#!/usr/bin/env python3
"""The Saturn disc image and its cue sheet from a directory of files and IP.BIN, in Python (no xorrisofs).
usage: mkiso.py CD_DIR IP.BIN OUT.iso [--date YYYYMMDDHHMMSS] [--dates-from OLD.iso]

The layout Yaul's make-iso gets from xorrisofs (--norock, -iso-level 1, the SEGA names; measured on every image in build-sat):
IP.BIN in sectors 0-15; the primary volume descriptor at 16 and the terminator at 17; the root directory from 18; the little-
and big-endian path tables after it; the files from sector 33 in name order; 150 sectors of padding. Every date is --date (UTC;
default 2000-01-01), or with --dates-from those of an earlier image (for comparing the two byte for byte)."""
import os, struct, sys

S = 2048


def both16(v): return struct.pack('<H', v) + struct.pack('>H', v)
def both32(v): return struct.pack('<I', v) + struct.pack('>I', v)


def rec_date(d): return bytes([d[0] - 1900, d[1], d[2], d[3], d[4], d[5], 0])
def vd_date(d): return ('%04d%02d%02d%02d%02d%02d00' % d).encode() + b'\0'


def record(name, lba, size, date, flags):
    n = len(name); r = bytes([0, 0]) + both32(lba) + both32(size) + rec_date(date) + bytes([flags, 0, 0]) + both16(1) + bytes([n]) + name
    r += bytes(len(r) % 2); return bytes([len(r)]) + r[1:]


def iso_key(n): # ISO 9660's order: the name, then the extension, each padded with spaces
    b, _, e = n.partition('.'); return (b.ljust(8), e.ljust(3))


def old_dates(path):
    """the dates of an earlier image: its volume's and each file's"""
    f = open(path, 'rb'); f.seek(16 * S); p = f.read(S); v = p[813:827].decode()
    vol = tuple(int(v[i:j]) for i, j in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14)))
    lba, size = struct.unpack_from('<I', p, 158)[0], struct.unpack_from('<I', p, 166)[0]; f.seek(lba * S); r = f.read(size); o = 0; files = {}
    while o < len(r):
        if not r[o]: o = (o // S + 1) * S; continue
        n = r[o + 33:o + 33 + r[o + 32]]
        if n not in (b'\0', b'\1'): files[n.decode().split(';')[0]] = (r[o + 18] + 1900, *r[o + 19:o + 24])
        o += r[o]
    return vol, files


def main():
    a = sys.argv[1:]; opt = {}
    while len(a) > 3 and a[-2].startswith('--'): opt[a[-2]] = a[-1]; a = a[:-2]
    if len(a) != 3: sys.exit(__doc__)
    cd, ip, out = a; ds = opt.get('--date', '20000101000000')
    vol = tuple(int(ds[i:j]) for i, j in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14))); fdates = {}
    if '--dates-from' in opt: vol, fdates = old_dates(opt['--dates-from'])
    names = sorted((n for n in os.listdir(cd) if os.path.isfile(os.path.join(cd, n))), key=iso_key)
    for n in names:
        b, _, e = n.partition('.')
        if n != n.upper() or len(b) > 8 or len(e) > 3 or not b: sys.exit(f'mkiso: {n}: not an ISO 9660 level 1 name')
    for t in ('ABS.TXT', 'BIB.TXT', 'CPY.TXT'):
        if t not in names: sys.exit(f'mkiso: {t} missing (make-iso writes "empty")')
    sizes = [os.path.getsize(os.path.join(cd, n)) for n in names]
    recs = [len(record((n + ';1').encode(), 0, 0, vol, 0)) for n in names]
    dsec, used = 1, 68 # the root's sectors: '.' and '..', then the files' records, none across a sector's end
    for r in recs:
        if used + r > S: dsec += 1; used = 0
        used += r
    L, M = 18 + dsec, 19 + dsec; at = 33; lbas = []
    if M >= at: sys.exit('mkiso: too many files for the layout measured')
    for z in sizes: lbas.append(at); at += -(-z // S)
    total = at + 150
    root = bytearray(); cur = bytearray(record(b'\0', 18, dsec * S, vol, 2) + record(b'\1', 18, dsec * S, vol, 2))
    for n, l, z in zip(names, lbas, sizes):
        r = record((n + ';1').encode(), l, z, fdates.get(n, vol), 0)
        if len(cur) + len(r) > S: root += cur.ljust(S, b'\0'); cur = bytearray()
        cur += r
    root += cur.ljust(S, b'\0')
    ipb = open(ip, 'rb').read()
    if len(ipb) > 16 * S: sys.exit('mkiso: IP.BIN is larger than the system area')
    pt = bytes([1, 0]) + struct.pack('<I', 18) + struct.pack('<H', 1) + b'\0\0'; ptm = bytes([1, 0]) + struct.pack('>I', 18) + struct.pack('>H', 1) + b'\0\0'
    sp = lambda s, n: s.encode().ljust(n, b' ')
    pvd = (b'\x01CD001\x01\0' + sp('SEGA SEGASATURN', 32) + sp('', 32) + bytes(8) + both32(total) + bytes(32) + both16(1) + both16(1) + both16(S)
           + both32(10) + struct.pack('<I', L) + struct.pack('<I', 0) + struct.pack('>I', M) + struct.pack('>I', 0)
           + record(b'\0', 18, dsec * S, vol, 2) + sp('', 128) + sp('SEGA ENTERPRISES, LTD.', 128) + sp('SEGA ENTERPRISES, LTD.', 128)
           + sp('SEGA ENTERPRISES, LTD.', 128) + sp('CPY_TXT', 37) + sp('ABS_TXT', 37) + sp('BIB_TXT', 37)
           + vd_date(vol) + vd_date(vol) + b'0000000000000000\0' + b'0000000000000000\0' + b'\x01\0' + sp('', 512)).ljust(S, b'\0')
    with open(out + '.new', 'wb') as o:
        o.write(ipb.ljust(16 * S, b'\0')); o.write(pvd); o.write((b'\xffCD001\x01').ljust(S, b'\0')); o.write(root)
        o.write(pt.ljust(S, b'\0')); o.write(ptm.ljust(S, b'\0')); o.write(bytes((33 - 20 - dsec) * S))
        for n, z in zip(names, sizes):
            with open(os.path.join(cd, n), 'rb') as f:
                while True:
                    b = f.read(1 << 20)
                    if not b: break
                    o.write(b)
            o.write(bytes(-z % S))
        o.write(bytes(150 * S))
    os.replace(out + '.new', out)
    cue = os.path.splitext(out)[0] + '.cue'
    open(cue, 'w').write(f'FILE "{os.path.basename(out)}" BINARY\n  TRACK 01 MODE1/2048\n    INDEX 01 00:00:00\n')
    print(f'{out}: {len(names)} files, {total} sectors; {cue}')


main()
