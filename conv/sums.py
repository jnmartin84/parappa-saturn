#!/usr/bin/env python3
"""SUMS.BIN: a 16-bit sum for every sector of the disc's files but the songs (which have their own), for saturn/src/files.c.
usage: sums.py CD_DIR. Big-endian: 'PSUM', files, sums; a file: name (12), sectors, first sum; then the sums."""
import os, struct, sys
d = sys.argv[1]; F = []; S = []
for n in sorted(os.listdir(d)):
    if n.endswith(('.MUS', '.FLM')) or n == 'SUMS.BIN' or not os.path.isfile(os.path.join(d, n)): continue
    b = open(os.path.join(d, n), 'rb').read(); b += bytes(-len(b) % 2048); F.append((n, len(b) // 2048, len(S)))
    for i in range(0, len(b), 2048):
        s = sum(struct.unpack_from('>512I', b, i)) & 0xFFFFFFFF; S.append((s + (s >> 16)) & 0xFFFF)
o = struct.pack('>4sII', b'PSUM', len(F), len(S)) + b''.join(struct.pack('>12sII', n.encode(), c, a) for n, c, a in F) + struct.pack(f'>{len(S)}H', *S)
open(os.path.join(d, 'SUMS.BIN'), 'wb').write(o); print(f'SUMS.BIN: {len(F)} files, {len(S)} sectors, {len(o)} bytes')
