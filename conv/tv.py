#!/usr/bin/env python3
"""Stage 4's television set, the frame round the teacher, for VDP2 (saturn/src/view.c). usage: tv.py <iso dir> <out dir>
The PS1 lays six sprites over the whole picture (pages 8 and 9, six palettes); dot 15 is the screen: clear, or black when the set is off (the game changes
that colour: func_801CB650_comod5). S5.TV, big-endian: 16 colours; cells, how many (a halfword before them); names of 64 x 64 cells: the set with a clear
screen from row 0, with a black one from row 32."""
import os, sys, struct
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import numpy as np
from quads import images, c555
iso, out = sys.argv[1:3]; vr = images(iso, '5')
PARTS = [(0, 0, 160, 86, 8, 20, 0, 485), (160, 0, 160, 86, 8, 20, 86, 486), (0, 86, 92, 75, 8, 20, 172, 487), (228, 86, 92, 75, 8, 112, 172, 488), (0, 161, 160, 79, 9, 0, 0, 489), (160, 161, 160, 79, 9, 0, 79, 490)]
pic = np.zeros((240, 320), np.int32); HOLE = 0x10000 # (what the six do not cover is screen, too, but always clear)
for x, y, w, h, page, u, v, row in PARTS:
    for j in range(h):
        for i in range(w):
            n = int(vr[(page >> 4 & 1) * 256 + v + j, (page & 15) * 64 + (u + i) // 4]) >> 4 * ((u + i) & 3) & 15; c = int(vr[row, 48 + n])
            pic[y + j, x + i] = HOLE if n == 15 else c | 0x8000 if c else 0
u, n = np.unique(pic[(pic != 0) & (pic != HOLE)], return_counts=True); order = u[np.argsort(-n)]; keep = order[:13]; P = c555(keep.astype(np.uint16)).astype(float); black = 15
to = {int(x): 1 + int(((P - c555(np.array([x], np.uint16)).astype(float)) ** 2).sum(1).argmin()) for x in u}
ix = [np.vectorize(lambda c: hole if c == HOLE else to.get(int(c), 0), otypes=[np.uint8])(pic) for hole in (0, black)]
cells = {bytes(32): 0}; names = np.zeros((64, 64), np.uint16)
for k, a in enumerate(ix):
    for cy in range(30):
        for cx in range(40): c = a[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]; names[32 * k + cy, cx] = cells.setdefault((c[:, ::2] << 4 | c[:, 1::2]).tobytes(), len(cells))
pal = [0] + [int(c) for c in keep] + [0] * (14 - len(keep)) + [0x8000]
open(out + '/S5.TV', 'wb').write(struct.pack('>16H', *pal) + struct.pack('>H', len(cells)) + names.astype('>u2').tobytes() + b''.join(cells)); print(f'S5.TV: {len(cells)} cells, {len(u)} colours in {len(keep)}')
