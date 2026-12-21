#!/usr/bin/env python3
"""Stage 2's road for VDP2's turning layer, RBG0 (saturn/src/road.c). usage: road.py <iso dir> <view dir, or the recipe> <out dir>
The road is one flat model, ROAD, twelve times in a row, 5,000 units apart (the table D_801D2218 of the stage's code; the last but one growing);
the camera never leans sideways. So: a picture of 512 x 256 dots of 16 colours that VDP2 repeats, its left half the model from above, its
right half empty. S2.RD, big-endian: 'PARD', model's name (crc32), 16 colours, then the dots, two a byte."""
import os, pickle, struct, sys, zlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
from psx import look
from quads import images
iso, view, out = sys.argv[1:4]; W, L, WIDE, LONG = 256, 256, 10800, 5000
if view.endswith('.gz'): # the recipe (tools/saturn/kit/derived.py) in place of the study: the same model, from the disc
    import gzip; sys.path.insert(0, H + '/../kit'); import models; K = [models.build_model(r, models.objects(iso, 2)) for r in pickle.load(gzip.open(view, 'rb'))['2']['models']]
else: K = pickle.load(open(f'{view}/s2/tight.pkl', 'rb'))
m = [x for x in K if x['name'] == 'ROAD'][0]; vr = images(iso, '2'); P = np.array(m['P'], float)[:, :3]; a = np.zeros((L, W), np.uint16)
assert abs(P[:, 1]).max() < 1
X = (np.arange(W) + .5) * WIDE / W - WIDE / 2; Z = (np.arange(L) + .5) * LONG / L - LONG / 2
for p in m['pieces']:
    C = np.array([P[c] if not isinstance(c, list) else sum(P[v] * w for v, w in c) for c in p['c']])
    if len(C) == 3: raise SystemExit('road: a triangle')
    u, v = C[1] - C[0], C[3] - C[0]; assert np.abs(C[0] + u + v - C[2]).max() < 3
    d = u[0] * v[2] - u[2] * v[0]; xx, zz = np.meshgrid(X - C[0][0], Z - C[0][2]); s = (xx * v[2] - zz * v[0]) / d; t = (zz * u[0] - xx * u[2]) / d; on = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
    if p['g'] is None: c = p['col'][0]; a[on] = 0x8000 | (c & 255) >> 3 | (c >> 8 & 255) >> 3 << 5 | (c >> 16 & 255) >> 3 << 10
    else: g = look(vr, p['tp'], p['cl'], *p['g']).astype(np.uint16); a[on] = g[(t[on] * g.shape[0]).astype(int), (s[on] * g.shape[1]).astype(int)] | 0x8000
assert (a != 0).all(); C = sorted(set(a.ravel().tolist())); assert len(C) < 16, len(C)
ix = np.zeros((L, 512), np.uint8); ix[:, :W] = np.searchsorted(C, a) + 1
open(out + '/S2.RD', 'wb').write(struct.pack('>4sI16H', b'PARD', zlib.crc32(b'ROAD'), 0, *C, *[0] * (15 - len(C))) + (ix[:, ::2] << 4 | ix[:, 1::2]).tobytes()); print(f'S2.RD: {len(C)} colours')
