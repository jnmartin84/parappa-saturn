"""The textures that change in a stage (mouths, eyes, hands): the game copies pictures of its archive (files of the blocks of type 3,
Tim_LoadImage) over places in the PS1's video RAM. For quads.py."""
import collections, glob, os, re, struct
import numpy as np
from psx import logs
def files3(iso, s):
    """the archive's files of type 3 in order: number, name, and a picture's place and dots"""
    d = open(f'{iso}/S{s}/COMPO0{s}.INT', 'rb').read(); p = n = 0
    while p + 16 <= len(d):
        t, c, sec, _ = struct.unpack_from('<iIII', d, p)
        if t not in (1, 2, 3): return
        q = p + 0x2000
        for i in range(c):
            z, = struct.unpack_from('<I', d, p + 16 + 20 * i); nm = d[p + 20 + 20 * i:p + 36 + 20 * i].split(b'\0')[0].decode('latin1')
            if t == 3:
                fl = struct.unpack_from('<I', d, q + 4)[0] if z > 20 and d[q:q + 4] == b'\x10\0\0\0' else 99
                if fl < 16:
                    a = q + 8
                    if fl & 8: a += struct.unpack_from('<I', d, a)[0]
                    if a + 12 <= q + z: _, x, y, w, h = struct.unpack_from('<I4H', d, a)
                    if a + 12 <= q + z and a + 12 + w * h * 2 <= q + z: yield n, nm, (x, y, w, h), d[a + 12:a + 12 + w * h * 2]
                n += 1
            q += z
        p += 0x2000 + sec * 2048
class Mouths:
    def __init__(m, iso, view, s, slot, given=None):
        """given: (used, seen), from the recipe (tools/saturn/kit/derived.py) in place of the captures"""
        m.at = {}; m.pics = []; m.tims = []; m.combos = []; m.tex = []
        L = []
        if given is None:
            for p in sorted(glob.glob(os.path.join(view, '..', 'capture', 'vram_*.bin.gz')) + glob.glob(os.path.join(view, '..', 'capture', 'x_vram_*.bin.gz'))):
                L += logs([p]).get(int(slot), [])
            used = {(x, y, w, h) for _, ch in L for _, x, y, w, h, _, _ in ch}
        else: used = set(map(tuple, given[0]))
        m.used = used
        for n, nm, r, d in files3(iso, s):
            if r not in used: continue
            if r not in m.at: m.at[r] = len(m.pics); m.pics.append([])
            k = m.at[r]; have = [p[1] for p in m.pics[k]]
            if d not in have: m.pics[k].append((nm, d))
            m.tims.append((n, k, [p[1] for p in m.pics[k]].index(d)))
        m.places = list(m.at); idx = [{p[1]: i for i, p in enumerate(q)} for q in m.pics]; num = lambda s: (re.findall(r'(\d+)\.', s) or ['?'])[-1]
        if given is not None: m.seen = [tuple(x) for x in given[1]]; return
        seen = set()
        for snap, ch in L: # every state the places were in together
            st = [idx[k].get(snap[y:y + h, x:x + w].astype('<u2').tobytes(), 0) for k, (x, y, w, h) in enumerate(m.places)]; j = 0; seen.add(tuple(st))
            while j < len(ch):
                f = ch[j][0]
                while j < len(ch) and ch[j][0] == f:
                    _, x, y, w, h, _, d = ch[j]; j += 1
                    if (x, y, w, h) in m.at: k = m.at[x, y, w, h]; st[k] = idx[k].get(d.astype('<u2').tobytes(), st[k])
                seen.add(tuple(st))
        for v in {num(p[0]) for q in m.pics for p in q}: # and those nobody saw: the same number everywhere
            seen.add(tuple(next((i for i, p in enumerate(q) if num(p[0]) == v), 0) for q in m.pics))
        m.seen = sorted(seen)
    def touching(m, p):
        """the places a piece's texels lie in"""
        if not m.places: return []
        U, V, mk = p['fine']; d = p['tp'] >> 7 & 3; u = (U & 255) >> (2 if d == 0 else 1 if d == 1 else 0); x = (p['tp'] & 15) * 64 + u; y = (p['tp'] >> 4 & 1) * 256 + (V & 255)
        if mk is not None: x, y = x[mk], y[mk]
        return [k for k, (a, b, w, h) in enumerate(m.places) if ((x >= a) & (x < a + w) & (y >= b) & (y < b + h)).any()]
    def states(m, ks):
        """the pictures those places can hold together: one for each way, (numbers, video RAM patches)"""
        o = {}
        for st in m.seen: o.setdefault(tuple(st[k] for k in ks), None)
        if len(ks) == 1: o = {(i,): None for i in range(len(m.pics[ks[0]]))}
        for c in sorted(o): yield c, [(m.places[k], np.frombuffer(m.pics[k][i][1], '<u2')) for k, i in zip(ks, c)]
    def block(m):
        b = struct.pack('>3H', len(m.places), len(m.tims), len(m.tex)) + b''.join(struct.pack('>HBB', *t) for t in m.tims)
        for t, ks, v, near in m.tex: # near: in a stage with a cartridge file, one whose pictures are all in VDP1's memory
            b += struct.pack('>HBB4B', t, len(ks) | near << 7, len(v), *(ks + [0] * 4)[:4])
            for c, (at, pal) in v: b += struct.pack('>4BHH', *(list(c) + [0] * 4)[:4], at, pal)
        return b
