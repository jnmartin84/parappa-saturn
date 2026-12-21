#!/usr/bin/env python3
"""The 2D art that stays in view through a stage (labels, letters, prompts): Sn.HD, the PS1's two texture pages 62 and 63 as the stage
loads them, and their palettes. usage: hud2d.py <iso dir> <out dir> STAGE...
  2 x 32 KB: 256 rows of 128 bytes, the left dot in a byte's high half; then 32 rows (480 to 511) of 4 palettes of 16, big-endian"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import numpy as np
from quads import images
iso, out = sys.argv[1:3]
for s in sys.argv[3:]:
    vr = images(iso, s); f = b''
    for x in (896, 960): b = np.frombuffer(vr[256:512, x:x + 64].astype('<u2').tobytes(), np.uint8); f += ((b & 15) << 4 | b >> 4).astype(np.uint8).tobytes()
    f += vr[480:512, 256:320].astype('>u2').tobytes(); open(f'{out}/S{s}.HD', 'wb').write(f); print(f'S{s}.HD: {len(f) // 1024} KB')
