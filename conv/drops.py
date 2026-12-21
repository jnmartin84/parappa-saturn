#!/usr/bin/env python3
"""Stage 5's falling drops for VDP2 (saturn/src/view.c). usage: drops.py <iso dir> <out dir>
The PS1 lays a picture of 64 x 64 dots, repeated and sliding, over the stage while the rapping is bad (GsSortFixBg32: the four GsCELLs at
D_801D47F0 of the stage's code, texture page 0x19 from u 192, palette 0x7B05). S6.DR, big-endian: 16 colours, then 64 cells of 8 x 8;
then the four heads that fly about its second room (page 24, sprites drawn larger and smaller): each 16 colours and 40 x 36 dots, the clear ones 0."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import numpy as np
from quads import images
iso, out = sys.argv[1:3]; vr = images(iso, '6'); PAGE, U, CLUT = 0x19, 192, 0x7B05
x = (PAGE & 15) * 64 + U // 4; b = np.frombuffer(vr[256:320, x:x + 16].astype('<u2').tobytes(), np.uint8).reshape(64, 32); ix = np.stack([b & 15, b >> 4], 2).reshape(64, 64)
pal = [int(c) for c in vr[CLUT >> 6, (CLUT & 63) * 16:(CLUT & 63) * 16 + 16]]; C = sorted({c for c in pal if c}); assert len(C) < 16
new = np.array([C.index(c) + 1 if c else 0 for c in pal], np.uint8)[ix]; assert 0 < (new != 0).sum() < 1024 # the rest lets the stage through
cells = new.reshape(8, 8, 8, 8).swapaxes(1, 2).reshape(64, 8, 8)
HEADS = [(96, 0, 36, 36, 489), (64, 0, 32, 32, 480), (0, 0, 32, 32, 490), (32, 0, 32, 32, 481)]; more = b''
for u, v, w, h, cy in HEADS:
    c = vr[cy, 96:112]; a = np.zeros((36, 40), np.uint8)
    for j in range(h):
        for i in range(w): a[j, i] = vr[256 + v + j, 512 + (u + i) // 4] >> 4 * ((u + i) & 3) & 15
    clear = [k for k in range(16) if not c[k]]; assert 0 in clear or not (a[:h, :w] == 0).any() or clear, u
    L = [int(x) | 0x8000 if x else 0 for x in c]
    if c[0]: a = np.where(a == 0, 255, a); z = clear[-1]; L[z] = int(c[0]) | 0x8000; a = np.where(a == z, 0, np.where(a == 255, z, a)); L[0] = 0; a[h:] = 0; a[:, w:] = 0
    a = np.isin(a, [k for k in range(1, 16) if L[k]]) * a; more += np.array(L, '>u2').tobytes() + (a[:, ::2] << 4 | a[:, 1::2]).astype(np.uint8).tobytes()
open(out + '/S6.DR', 'wb').write(np.array([0] + [c | 0x8000 for c in C] + [0] * (15 - len(C)), '>u2').tobytes() + (cells[..., ::2] << 4 | cells[..., 1::2]).tobytes() + more); print(f'S6.DR: {len(C)} colours')
# S6.CL: the mask with a hole like a cloud that lies over the film after a lost song (the sprite D_8004EB20: 256 x 144 dots at 640, 340, palette 96, 500), as it is in the PS1's memory
open(out + '/S6.CL', 'wb').write(vr[500, 96:112].astype('>u2').tobytes() + vr[340:484, 640:704].astype('>u2').tobytes())
