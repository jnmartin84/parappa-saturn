"""The distribution build's program has its text zeroed (kit/blank.py); this puts it back from the user's own PS1 disc.

  text.py map LOCAL DIST ISO MAP.json    our side: LOCAL and DIST hold the program files (A.BIN, S*.OVL) of the ordinary and the
                                         distribution build. Every run where they differ is found in the PS1 file it came from;
                                         the map keeps where (Saturn file, offset, length; PS1 file, offset; CRC-32; 2 where 16-bit numbers are swapped) and each file's
                                         SHA-256 before and after. No bytes of the disc are in it.
  text.py fill MAP ISO DIST OUT          the kit: DIST's program files with the text from ISO (the extracted PS1 disc) in OUT,
                                         each checked against the map's SHA-256.
"""
import hashlib, json, os, re, shutil, sys, zlib

SOURCE = {'A.BIN': 'SCUS_941.83', **{f'S{n}.OVL': f'S{n}/COMOD{n}.BIN' for n in '0123456789'}}  # program file: the PS1 file its data is from
GAP = 16  # runs this close, with only zeros between, are one string table


def runs(a, b):
    """[lo, hi) where a and b differ, joined across short gaps of zeros"""
    out = []
    for m in re.finditer(rb'[^\0]+', bytes(x ^ y for x, y in zip(a, b))):
        lo, hi = m.span()
        if out and lo - out[-1][1] <= GAP and not any(a[out[-1][1]:lo]): out[-1][1] = hi
        else: out.append([lo, hi])
    return out


def find(iso, src, b, cache={}):
    """(PS1 file, offset) of b: in its own file first, else any file of the disc"""
    def data(n):
        if n not in cache: cache[n] = open(f'{iso}/{n}', 'rb').read()
        return cache[n]
    a = data(src).find(b)
    if a >= 0: return src, a
    for r, _, fs in sorted(os.walk(iso)):
        for f in sorted(fs):
            n = os.path.relpath(os.path.join(r, f), iso)
            if n.upper().endswith(('.STR', '.XA', '.XA1', '.XA2')): continue
            a = data(n).find(b)
            if a >= 0: return n, a
    return None


def sha(b): return hashlib.sha256(b).hexdigest()


def swap(b): return b''.join(b[i:i + 2][::-1] for i in range(0, len(b), 2))


def main():
    cmd = sys.argv[1]
    if cmd == 'map':
        local, dist, iso, out = sys.argv[2:6]; M = {}; total = 0
        for f in sorted(os.listdir(dist)):
            if f not in SOURCE: continue
            a, b = open(f'{local}/{f}', 'rb').read(), open(f'{dist}/{f}', 'rb').read()
            if len(a) != len(b): sys.exit(f'text: {f}: {len(a)} bytes against {len(b)}: the builds differ in more than text')
            refs = []
            for lo, hi in runs(a, b):
                if any(b[lo:hi]): sys.exit(f'text: {f} at {lo:#x}: the distribution build is not zero there: the builds differ in more than text')
                parts = [(lo, hi)]
                if find(iso, SOURCE[f], a[lo:hi]) is None:  # a table not in one piece on the disc: its strings one by one
                    parts = [(lo + m.start(), lo + m.end()) for m in re.finditer(rb'[^\0]+', a[lo:hi])]
                for x, y in parts:
                    w = 1; h = find(iso, SOURCE[f], a[x:y])
                    if h is None:  # the printable bytes of an array of 16-bit numbers: big-endian here, little on the disc
                        w = 2; x, y = x & ~1, (y + 1) & ~1; h = find(iso, SOURCE[f], swap(a[x:y]))
                    if h is None: sys.exit(f'text: {f} at {x:#x}, {y - x} bytes: not on the disc')
                    refs.append([x, y - x, h[0], h[1], zlib.crc32(a[x:y]), w]); total += y - x
            M[f] = dict(dist=sha(b), done=sha(a), refs=refs)
            print(f'{f}: {len(refs)} runs, {sum(r[1] for r in refs)} bytes, from {sorted({r[2] for r in refs})}')
        json.dump(M, open(out, 'w'), indent=0); print(f'{out}: {total} bytes in all, by reference')
    elif cmd == 'fill':
        mp, iso, dist, out = sys.argv[2:6]; M = json.load(open(mp)); os.makedirs(out, exist_ok=True); cache = {}; done = {}
        for f, m in M.items():
            b = bytearray(open(f'{dist}/{f}', 'rb').read())
            if sha(b) != m['dist']: sys.exit(f'text: {dist}/{f} is not the distribution build this map is for')
            for x, n, src, at, crc, w in m['refs']:
                if src not in cache: cache[src] = open(f'{iso}/{src}', 'rb').read()
                t = cache[src][at:at + n]
                if w == 2: t = swap(t)
                if len(t) != n or zlib.crc32(t) != crc: sys.exit(f'text: {src} at {at}: not the bytes expected (another disc or region, or a bad copy?)')
                b[x:x + n] = t
            if sha(b) != m['done']: sys.exit(f'text: {f} filled is not the expected file')
            done[f] = b
        for f, b in done.items(): open(f'{out}/{f}', 'wb').write(b)  # (only when every one is right)
        print(f'text: {len(M)} program files filled and checked')
    else: sys.exit(__doc__)


if __name__ == '__main__': main()
