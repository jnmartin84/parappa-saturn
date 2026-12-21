#!/usr/bin/env python3
"""A stage's sounds for the Saturn: Sn.SB from the VAB in Sn/COMPO0n.INT, its samples as 8-bit PCM at the PS1's rates, each brought to full
scale (how much is kept, for the slot's level). usage: mksfx.py <iso dir> <out dir> STAGE...
  big-endian: 'PASB', samples, offsets of: the VAB's header (as it was, little-endian), the table, the data;
  table, a sample: offset in the data, length, what to take off its level again in 0.375 dB steps, the sample it goes back to
  at its end (-1: it stops)"""
import math, os, struct, sys
from decimal import Decimal, localcontext
F = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)]
def steps(peak):
    """0.375 dB steps to full scale: int(-20 log10(peak / 32512) / .375), at most 160, in whole numbers (the largest k with
    10^(3k) peak^160 <= 32512^160) so that no machine's log10 decides it; the same as the Mac's float for every peak"""
    if peak >= 32512: return 0
    k = 0
    while k < 160 and 10 ** (3 * (k + 1)) * peak ** 160 <= 32512 ** 160: k += 1
    return k
with localcontext() as _c:  # 10 ** (k * .375 / 20) / 256 with the exponent as the float it is, by decimal (software: the same everywhere; libm's pow is not)
    _c.prec = 60; GAIN = [float(Decimal(10) ** Decimal(k * .375 / 20)) / 256 for k in range(161)]
def vab(d):
    p = 0
    while True:
        t, c, n, _ = struct.unpack_from('<iIII', d, p)
        if t == 2: a, b = (struct.unpack_from('<I', d, p + 16 + 20 * i)[0] for i in range(2)); q = p + 0x2000; return d[q:q + a], d[q + a:q + a + b]
        assert t in (1, 3), 'no sounds'
        p += 0x2000 + n * 2048
def decode(a):
    """samples, and where it goes back to at its end (-1: it stops)"""
    out = []; s1 = s2 = 0; loop = 0
    for o in range(0, len(a) - 15, 16):
        if a[o + 1] & 4: loop = len(out)
        sh, f = a[o] & 15, min(a[o] >> 4, 4); sh = 9 if sh > 12 else sh; k0, k1 = F[f]
        for b in a[o + 2:o + 16]:
            for n in (b & 15, b >> 4):
                v = ((n << 12) - (65536 if n > 7 else 0) >> sh) + (s1 * k0 + s2 * k1 + 32 >> 6); v = max(-32768, min(32767, v)); out.append(v); s2, s1 = s1, v
        if a[o + 1] & 1: return out, loop if a[o + 1] & 2 else -1
    return out, -1
iso, dest = sys.argv[1:3]
for s in sys.argv[3:]:
    vh, vb = vab(open(f'{iso}/' + dict(C='S0/COMMON.INT', Y='S0/YCOMPO.INT', Z='S0/ZCOMPO.INT').get(s, f'S{s}/COMPO0{s}.INT'), 'rb').read()); progs, = struct.unpack_from('<H', vh, 0x12); n = vh[0x16]; z = struct.unpack_from('<256H', vh, 2080 + 512 * progs)
    for t in range(2080, 2080 + 512 * progs, 32): assert struct.unpack_from('<h', vh, t + 22)[0] == 0 or vh[t + 16:t + 20] == b'\xff\x80\xc0\x1f', 'an envelope that is not on and off'
    at = z[0] * 8; tab = b''; data = b''
    for v in z[1:n + 1]:
        x, loop = decode(vb[at:at + v * 8]); at += v * 8; peak = max(map(abs, x), default=0) or 1; k = steps(peak); g = GAIN[k]
        p = bytes(max(-128, min(127, math.floor(y * g + .5))) & 255 for y in x); tab += struct.pack('>IIIi', len(data), len(p), k, loop); data += p + bytes(-len(p) % 4)
    vh += bytes(-len(vh) % 4); o = 20 + len(vh); f = struct.pack('>4sIIII', b'PASB', n, 20, o, o + len(tab)) + vh + tab + data
    open(f'{dest}/S{s}.SB', 'wb').write(f); print(f'S{s}.SB: {n} samples, {len(data)//1024} KB')
