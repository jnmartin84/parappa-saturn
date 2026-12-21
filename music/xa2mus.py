#!/usr/bin/env python3
"""The disc's XA sound to the Saturn's .MUS stream, in Python and numpy (making the assets needs no C compiler).
usage: xa2mus.py songmono DISC.bin LBA SECTORS OUT CHANNEL...
Byte for byte the output of r4mus.c's songmono (the C version this matches; the stream's format is described at its top).

An XA channel of a song or a film: mono 37.8 kHz 4-bit sectors eight apart (each unit taken over code for code where one of
the stream's forms of its filter gives XA's samples, otherwise searched), or stereo (the bonus stage: both sides into one,
every unit searched). The channels are encoded in parallel processes."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SECTOR, SEC_HDR, UNIT, UNIT_BYTES, SEC_PAIRS, MAGIC, NF, MAX_SHIFT = 2048, 32, 28, 15, 67, 0x5241, 12, 12
CYC_BUS6 = (1268, 2388, 3620, 3676, 7978, 7978, 7978, 5570, 2388, 2276, 2220, 2332); PAIR_BUS6 = 294
XA_K0, XA_K1 = (0, 60, 115, 98), (0, 0, -52, -55)
STREAM_SET = (0, 14, 15, 16, 18, 19, 20, 17, 50, 51, 52, 53)
STREAM_ORDER = (0, 10, 9, 11, 1, 8, 2, 3, 7, 4, 5, 6)
NEXT = {0: 8, 1: 4, 2: 5, 3: 7, 7: 6, 4: 8, 5: 8, 6: 8} # unit_hint's chain: the fast form, for 3 the guarded 7, then XA's own sums


def w16(x): return ((x + 32768) & 0xFFFF) - 32768 # (int16_t) of an int, for Python ints and numpy arrays alike


def out1(f, s1, s2, v):
    """r4a_out: stream filter number f (0-11)'s sample from history s1, s2 and the code's value v (Python ints)"""
    if 4 <= f <= 6: k = f - 3; return max(-32768, min(32767, v + ((s1 * XA_K0[k] + s2 * XA_K1[k] + 32) >> 6)))
    d = w16(s1 - s2)
    if f == 0: p = 0
    elif f == 1: p = s1 - (w16(s1 + 7) >> 4)
    elif f == 2: c = w16(s1 + 31) >> 2; c = w16(c + d) >> 1; c = w16(c + d) >> 3; p = s1 + d - c
    elif f == 3: y = w16((s2 >> 1) + 16); y = w16(s1 + y) >> 2; y = w16(s2 + y) >> 2; y = w16(s1 + y) >> 1; p = d + y
    elif f == 7: y = (s2 >> 1) + 16; y = (s1 + y) >> 2; y = (s2 + y) >> 2; y = (s1 + y) >> 1; p = d + y
    else: e = w16(s2 - s1); p = s1 - e + (e >> (4, 2, 1, 3)[f - 8])
    return w16(w16(p) + v)


# the search (unit_cands, then the pick): every filter (rows) with every shift (columns) at once
_R = np.arange(MAX_SHIFT + 1, dtype=np.int64)[None, :]
_K0 = np.array(XA_K0[1:], np.int64)[:, None]; _K1 = np.array(XA_K1[1:], np.int64)[:, None]; _KS = np.array((4, 2, 1, 3), np.int64)[:, None]


def _preds(s1, s2):
    """r4a_out(f, s1, s2, 0) for each row; and for rows 4-6 (XA's sums with the clamp) the unclamped sum"""
    P = np.empty_like(s1); d = w16(s1 - s2)
    P[0] = 0
    a = s1[1]; P[1] = w16(a - (w16(a + 7) >> 4))
    a, b = s1[2], d[2]; c = w16(a + 31) >> 2; c = w16(c + b) >> 1; c = w16(c + b) >> 3; P[2] = w16(a + b - c)
    a, b = s1[3], s2[3]; y = w16((b >> 1) + 16); y = w16(a + y) >> 2; y = w16(b + y) >> 2; y = w16(a + y) >> 1; P[3] = w16(d[3] + y)
    x = (s1[4:7] * _K0 + s2[4:7] * _K1 + 32) >> 6
    a, b = s1[7], s2[7]; y = (b >> 1) + 16; y = (a + y) >> 2; y = (b + y) >> 2; y = (a + y) >> 1; P[7] = w16(d[7] + y)
    e = w16(s2[8:] - s1[8:]); P[8:] = w16(s1[8:] - e + (e >> _KS))
    return P, x


def _outs(P, x, v):
    o = w16(P + v); o[4:7] = np.clip(x + v[4:7], -32768, 32767); return o


def search(pcm, h):
    """every filter's best coding of the 28 samples (closed loop, the code nearest each sample, the first shift of least error),
    then the first in STREAM_ORDER of least error: (err, hdr, nibbles, (s1, s2))"""
    s1 = np.full((NF, MAX_SHIFT + 1), h[0], np.int64); s2 = np.full_like(s1, h[1]); err = np.zeros(s1.shape, np.float64)
    nib = np.empty((UNIT,) + s1.shape, np.int64)
    for i, t in enumerate(pcm):
        P, x = _preds(s1, s2); p0 = _outs(P, x, np.zeros_like(s1))
        q = (t - p0) >> _R
        c0 = np.clip(q, -8, 7); c1 = np.clip(q + 1, -8, 7)
        o0 = _outs(P, x, c0 << _R); o1 = _outs(P, x, c1 << _R)
        e0 = np.abs(t - o0); e1 = np.abs(t - o1); take = e1 < e0
        err += np.where(take, e1, e0).astype(np.float64) ** 2
        nib[i] = np.where(take, c1, c0) & 15
        s2 = s1; s1 = np.where(take, o1, o0)
    r = err.argmin(1) # (the first of least error: blk_encode's err < best)
    best = err[np.arange(NF), r]
    f = min(STREAM_ORDER, key=lambda f: (best[f], STREAM_ORDER.index(f)))
    return best[f], f << 4 | int(r[f]), [int(n) for n in nib[:, f, r[f]]], (int(s1[f, r[f]]), int(s2[f, r[f]]))


def hint(pcm, fr, nib, h):
    """unit_hint: XA's own codes, if one of the stream's forms of its filter gives the samples from history h"""
    f, rng = fr; q = [n - 16 if n & 8 else n for n in nib]
    while f < 8:
        s1, s2 = h; same = True
        for i in range(UNIT):
            o = out1(f, s1, s2, q[i] << (12 - rng)); s2, s1 = s1, o
            if o != pcm[i]: same = False; break
        if same: return 0.0, f << 4 | (12 - rng), list(nib), (s1, s2)
        f = NEXT[f]
    return None


def xa_params(g, unit):
    par = g[4 + unit]; f, r = par >> 4, par & 15
    return min(f, 3), (9 if r > 12 else r)


def xa_nibble(g, unit, i): return (g[16 + i * 4 + unit // 2] >> ((unit & 1) * 4)) & 15


def xa_decode_unit(g, unit, s1, s2, out):
    f, r = xa_params(g, unit); k0, k1 = XA_K0[f], XA_K1[f]
    for i in range(UNIT):
        t = w16(xa_nibble(g, unit, i) << 12) >> r
        s = max(-32768, min(32767, t + ((s1 * k0 + s2 * k1 + 32) >> 6))); s2, s1 = s1, s; out.append(s)
    return s1, s2


def channel(disc, lba, sectors, chan):
    """one channel's units: (header byte and nibbles, first history) for each, and its report line"""
    SF, SPS = 504, SEC_PAIRS * 2
    units = sectors * SF // UNIT; groups = (units + SPS - 1) // SPS; total = groups * SPS
    pcm = [0] * (total * UNIT); hints = [None] * total
    s1 = s2 = 0; last, nsec = -8, 0; hist = [0, 0, 0, 0]
    with open(disc, 'rb') as F:
        for i in range(sectors):
            F.seek((lba + i) * 2352); sec = F.read(2352)
            if len(sec) != 2352: sys.exit('xa2mus: short read of the disc image')
            if sec[17] != chan or not sec[18] & 4: continue
            if sec[19] == 1: # stereo (the bonus stage), 4 sectors apart: both sides into one, encoded anew
                if not nsec: hist = [0, 0, 0, 0]
                if nsec and i - last != 4: sys.exit("xa2mus: a stereo channel's sectors are not 4 apart")
                last, nsec = i, nsec + 1
                for k in range(18):
                    g = sec[24 + k * 128:152 + k * 128]; two = [[0] * 112, [0] * 112]
                    for unit in range(8):
                        ch = unit & 1; o = []
                        hist[ch * 2], hist[ch * 2 + 1] = xa_decode_unit(g, unit, hist[ch * 2], hist[ch * 2 + 1], o)
                        two[ch][(unit // 2) * 28:(unit // 2) * 28 + 28] = o
                    for n in range(112):
                        at = i * SF + k * 112 + n
                        if at < total * UNIT: s = two[0][n] + two[1][n]; pcm[at] = (s + (s < 0)) >> 1 # (C's / 2)
                continue
            if sec[19] != 0: sys.exit('xa2mus: not 37.8 kHz 4-bit XA')
            if nsec and i - last != 8: sys.exit("xa2mus: a channel's sectors are not 8 apart")
            last, nsec = i, nsec + 1
            for k in range(144):
                u = i * 18 + k
                if u >= total: break
                g = sec[24 + k // 8 * 128:152 + k // 8 * 128]
                hints[u] = (xa_params(g, k % 8), [xa_nibble(g, k % 8, n) for n in range(UNIT)])
                o = []; s1, s2 = xa_decode_unit(g, k % 8, s1, s2, o); pcm[u * UNIT:u * UNIT + UNIT] = o
    h = (0, 0); res = []; exact = 0; err = sig = 0.0; cost = [0.0] * 146; run = worst = sm = 0.0
    for u in range(total):
        p = pcm[u * UNIT:u * UNIT + UNIT]
        pick = hint(p, hints[u][0], hints[u][1], h) if hints[u] else None
        if pick is None: pick = search(p, h)
        res.append((pick[1], pick[2], h)); h = pick[3]
        exact += pick[0] == 0; err += pick[0]; sig += float(sum(x * x for x in p))
        cy = CYC_BUS6[pick[1] >> 4] + PAIR_BUS6 / 2; run += cy - cost[u % 146]; cost[u % 146] = cy; sm += cy
        worst = max(worst, run)
    have = 11289600.0 / 37800 * UNIT
    line = (f'channel {chan}: {nsec} XA sectors, {total * UNIT / 37800.0:.1f} s, units exact {100.0 * exact / total:.3f}%, '
            f'snr {10 * np.log10((sig + 1) / (err + 1e-3)):.1f} dB, 68000 {100 * sm / total / have:.1f}% average, {100 * worst / 146 / have:.1f}% worst half ring')
    return res, line


def scsp_pitch(rate):
    oct_, r = 0, rate / 44100.0
    while r < 1: r *= 2; oct_ -= 1
    while r >= 2: r /= 2; oct_ += 1
    fns = int(round((r - 1) * 1024)) # (lrint: no halves arise at 37,800)
    if fns == 1024: fns = 0; oct_ += 1
    return (oct_ & 15) << 11 | fns


def songmono(disc, lba, sectors, path, chans, jobs=None, say=print):
    SPS = SEC_PAIRS * 2; units = sectors * 504 // UNIT; groups = (units + SPS - 1) // SPS; total = groups * SPS; nch = len(chans)
    out = bytearray((1 + groups * nch) * SECTOR); be = lambda at, v, n: out.__setitem__(slice(at, at + n), (v & (1 << 8 * n) - 1).to_bytes(n, 'big'))
    out[0:4] = b'PMUS'; be(4, 1, 4); be(8, nch, 4); be(12, groups, 4); be(16, sectors, 4)
    jobs = jobs or min(nch, os.cpu_count() or 1)
    if jobs == 1: done = [channel(disc, lba, sectors, c) for c in chans] # (no pool: a caller that is a plain script would be run again in each worker)
    else:
        with ProcessPoolExecutor(jobs) as ex: done = list(ex.map(channel, [disc] * nch, [lba] * nch, [sectors] * nch, chans))
    pitch = scsp_pitch(37800)
    for c, (chan, (res, line)) in enumerate(zip(chans, done)):
        be(32 + c * 4, chan, 4)
        for u, (hdr, nib, h) in enumerate(res):
            d = (1 + (u // SPS) * nch + c) * SECTOR
            if u % SPS == 0:
                be(d, MAGIC, 2); out[d + 2] = chan & 255; out[d + 3] = (u == 0) | (u // SPS == groups - 1) << 1
                be(d + 4, u * UNIT, 4); be(d + 8, SEC_PAIRS, 2); be(d + 10, pitch, 2); be(d + 12, h[0], 2); be(d + 14, h[1], 2)
                be(d + 20, total * UNIT, 4); be(d + 24, 37800, 4); be(d + 28, u // SPS, 4)
            a = d + SEC_HDR + u % SPS * UNIT_BYTES; out[a] = hdr & 255
            for i in range(UNIT // 2): out[a + 1 + i] = nib[i * 2] << 4 | nib[i * 2 + 1]
        say(line)
    for k in range(1, 1 + groups * nch): # the last two bytes make the sector's 16-bit sum 0
        d = k * SECTOR; out[d + SECTOR - 2:d + SECTOR] = b'\0\0'
        s = int(np.frombuffer(out, '>u2', SECTOR // 2, d).sum(dtype=np.uint64)); be(d + SECTOR - 2, -s, 2)
    open(path, 'wb').write(out)
    say(f'{path}: {nch} channels, {groups} groups, {len(out) / 1e6:.1f} MB, {nch * 37800.0 / (SEC_PAIRS * 2 * UNIT):.1f} sectors a second')


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) < 6 or a[0] != 'songmono': sys.exit(__doc__)
    songmono(a[1], int(a[2]), int(a[3]), a[4], [int(c) for c in a[5:]])
