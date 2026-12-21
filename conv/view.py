#!/usr/bin/env python3
"""The view outside a stage's windows as a VDP2 layer: Sn.VW. usage: view.py <iso dir> <out dir> STAGE
Stage 1: the PS1 sorts 18 sprites that keep their places to one another in all of a play's frames (1,109 looked at), over a sky that
goes from the top of the screen down to the skyline's foot, all seen through half-white glass, which is mixed in here.
  Sn.VW, big-endian: 'PAVW', cells, offsets of: palettes (2 x 16 words), cells (4 bits a dot), names (128 x 64, two pages); then
  halfwords: the first sprite's page, u, v, w, h (how the Saturn knows it), its place in the picture x, y; the sky's height below
  it; (0: a plain sky, no glass) the sky's top and foot colours and what is under it, 8 bits a channel, glass not mixed in"""
import sys, os, struct
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import numpy as np
from psx import look
from quads import images
# x, y from the first sprite; u, v, w, h; its palette's row (comod1's table, as the capture of port/tools/scene_dump.c has it)
# stage 2: clouds and a skyline behind the town, nine sprites that keep their places to one another in all of a play's 922 frames; a plain sky, no glass
C1, C2, CITY = (0, 88, 64, 28, 500), (64, 88, 64, 28, 501), (0, 0, 256, 66, 502)
CLOUD, LINE, TOWER = (0, 189, 80, 22, 484), (0, 0, 256, 42, 485), (64, 42, 108, 109, 482)
VIEW = {'2': dict(page=45, cx=48, sky=0, top=(0, 0, 0), foot=(0, 0, 0), under=(0, 0, 0), glass=False,
    put=[(320 * i, 0, C1) for i in range(3)] + [(-143 + 320 * i, -46, C2) for i in range(3)] + [(-121 + 256 * i, 17, CITY) for i in range(3)]),
    '1': dict(page=42, cx=48, sky=110, top=(0x90, 0x18, 0), foot=(0xE8, 0x80, 0x3F), under=(0x5A, 0x3A, 0x65),
    put=[(x * 320 + a, b, CLOUD) for x in range(5) for a, b in ((0, 0), (-270, -35))] + [(-308 + 256 * i, 68, LINE) for i in range(7)] + [(510, -25, TOWER)])}
glass = lambda c: (c + 31) // 2
def main():
    iso, out, s = sys.argv[1:4]; V = VIEW[s]; vr = images(iso, s)
    x0 = -min(p[0] for p in V['put']); y0 = -min(p[1] for p in V['put']); pic = np.zeros((512, 2048), np.uint16)
    for x, y, (u, v, w, h, cy) in reversed(V['put']): # the first is on top
        a, b = np.meshgrid(np.arange(u, u + w), np.arange(v, v + h)); t = look(vr, V['page'], cy << 6 | V['cx'] >> 4, a, b); d = pic[y0 + y:y0 + y + h, x0 + x:x0 + x + w]; d[t != 0] = t[t != 0] | 0x8000
    pals = [[], []]; cells = {bytes(32): 0}; names = np.zeros((64, 256), np.uint16)
    for cy in range(64):
        for cx in range(256):
            c = pic[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]; k = sorted(set(c[c != 0].tolist()))
            if not k: continue
            for p in range(2):
                n = [x for x in k if x not in pals[p]]
                if len(pals[p]) + len(n) <= 15 and (p or not pals[p] or len(n) < len(k)): pals[p] += n; break
            else: raise SystemExit('more colours than two palettes hold')
            i = np.zeros((8, 8), np.uint8)
            for j, x in enumerate(pals[p]): i[c == x] = j + 1
            names[cy, cx] = cells.setdefault((i[:, ::2] << 4 | i[:, 1::2]).tobytes(), len(cells)) | p << 12
    mix = lambda w: 0x8000 | sum((glass(w >> 5 * i & 31) if V.get('glass', True) else w >> 5 * i & 31) << 5 * i for i in range(3))
    pb = b''.join(struct.pack('>16H', *([0] + [mix(x) for x in p]).__add__([0] * (15 - len(p)))) for p in pals)
    nb = b''.join(names[:, 64 * i:64 * i + 64].astype('>u2').tobytes() for i in range(4)); cb = b''.join(cells); u, v, w, h, _ = V['put'][0][2]
    f = struct.pack('>4s4I', b'PAVW', len(cells), 64, 128, 128 + len(cb)) + struct.pack('>8h', V['page'], u, v, w, h, x0, y0, V['sky']) + struct.pack('>9B', *V['top'], *V['foot'], *V['under'])
    open(f'{out}/S{s}.VW', 'wb').write(f.ljust(64, b'\0') + pb + cb + nb); print(f'S{s}.VW: {len(cells)} cells, {[len(p) for p in pals]} colours, {(len(cb)+len(nb))//1024} KB')
main()
