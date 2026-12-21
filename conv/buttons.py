#!/usr/bin/env python3
"""The Saturn's buttons where the PS1's are, on the pictures: A, B, C and Y for square, cross, circle and triangle, as the pad reads
them (C or Z for circle, A or X for square). usage: buttons.py <iso dir> <out dir>    (on what hud2d.py and arc.py wrote)
Two kinds. A shape that is the button (the rap bar's, the try-again prompt's: Sn.HD's page 63, and the stages' own TIMs) becomes its
letter in the shape's own dots, its outline and its fill on the clear round it, so every palette the game puts on it still fits.
A symbol on a button's disc (the menu, the dialogues, practice: SY.ARC, SZ.ARC) is cleared to the disc and the letter put there in the
symbol's dot. A picture is found by its name in the PS1 archive its ARC is made from (the same entries in the same order), and must be
the PS1's (the SHA-1 of its box), or this stops before writing anything."""
import hashlib, struct, sys
import numpy as np

BIG = dict(A='''
...#####... ..#######.. .###...###. .###...###. ###.....### ###.....### ###########
########### ###.....### ###.....### ###.....### ###.....###''', B='''
#########.. ##########. ###....###. ###....###. ###....###. #########.. ##########.
###.....### ###.....### ###.....### ########### ##########.''', C='''
...######.. .#########. ####....### ###......#. ###........ ###........ ###........
###........ ###......#. ####....### .#########. ...######..''', Y='''
###.....### ###.....### .###...###. ..###.###.. ...#####... ....###.... ....###....
....###.... ....###.... ....###.... ....###.... ....###....''')  # 11 x 12, on the shapes (twice that on the try-again prompt)
SMALL = dict(A='..###.. .##.##. ##...## ##...## ####### ####### ##...## ##...##', B='######. ##...## ##...## ######. ######. ##...## ##...## ######.',
             C='.#####. ##...## ##..... ##..... ##..... ##..... ##...## .#####.', Y='##....## .##..##. ..####.. ...##... ...##... ...##... ...##... ...##...')  # on a disc
# page 63's boxes (x0, y0, x1, y1, inclusive), the dot that is clear round each, its letter and scale, and the SHA-1 of the PS1's there
HD = [((224, 205, 239, 220), 3, 'C', 1, '95c3c8f173228adc91471c9b59d24b1adbe78cf5'), ((240, 205, 255, 220), 3, 'B', 1, '027bf598e423e4696972a77220afba1d944dd3a0'),
      ((224, 221, 238, 235), 3, 'Y', 1, '92827c68c52e21c017e0adced8f19495122fcce5'), ((241, 222, 254, 235), 3, 'A', 1, '0b51dbeb34ee5ec7e7fa995517818d098a093b01'),
      ((0, 169, 28, 202), 5, 'B', 2, '2d3565e0d6718e945766ff6e39ea0adede42ed46'), ((84, 169, 117, 202), 5, 'C', 2, '7cc37eee095ae2d7c8c16290719dc026b8866577')]
SAME = dict(C='S0/COMMON.INT', Y='S0/YCOMPO.INT', Z='S0/ZCOMPO.INT')  # as arc.py
def three(n): return [n + s for s in '123']  # a button's three pictures: dim, lit, chosen (the same dots, other palettes)
# shapes: (archive, pictures, box, the clear dot, letter, scale, SHA-1 of the box), the same pictures as page 63's, so the same boxes
SHAPE = [('Y', ['GUI_SANK'], (0, 0, 14, 14), *HD[2][1:])] + [(s, [n], box, *HD[i][1:]) for s in '123567' for n, box, i in (
    ('GUI_MARU', (0, 0, 15, 15), 0), ('GUI_PEKE', (0, 0, 15, 15), 1), ('GUI_SANK', (0, 0, 14, 14), 2), ('GUI_SIKA', (1, 1, 14, 14), 3),
    ('TRY_02', (0, 0, 28, 33), 4), ('TRY_03', (0, 0, 33, 33), 5), ('TRY_12', (0, 0, 28, 33), 4), ('TRY_13', (0, 0, 33, 33), 5))]
# symbols on a disc: (archive, pictures, box round the symbol, the disc's dot, the symbol's and its edge's, letter, SHA-1 of the box)
DISC = [('Z', three('MAIN_1B'), (50, 29, 64, 43), 0, 2, 1, 'B', '343c1f3f0e5f4102df28d596750a121f867e03a9'),    # LANGUAGE
        ('Z', three('MAIN_2B'), (65, 14, 80, 28), 0, 2, 1, 'B', 'fd823048a708333fc30e4608098c7abed50a9776'),    # HI-SCORE
        ('Z', three('MAIN_3B'), (52, 4, 65, 18), 0, 2, 1, 'B', '61ab277e31664ce693040477adbe0740afc23da3'),     # NORMAL
        ('Z', three('MAIN_4B'), (52, 4, 65, 18), 0, 14, 12, 'C', '564439470bbf6311886f48f8f1e36dab099959e0'),   # EASY
        ('Z', three('MAIN_5B'), (49, 29, 62, 41), 0, 6, 5, 'A', '016378bde3d37e9e8d835faa54d793ba78097c71'),    # PRACTICE
        ('Z', three('MAIN_6B'), (48, 17, 63, 31), 0, 3, 2, 'B', '66107e1befd6859c3e03f5870ff7072e1268854b'),    # STAGE SELECT
        ('Z', three('MAIN_7B'), (44, 12, 60, 26), 0, 3, 2, 'C', 'a7ff17c6ff8b7afbc804595981bc9aad8efd797e'),    # REPLAY
        ('Z', three('MAIN_8B'), (47, 12, 64, 27), 0, 8, 2, 'Y', '021deadca1d534a26a40bd4108597a66d5a1fd3a'),    # LOAD
        ('Z', three('ALER_2B'), (32, 3, 46, 17), 1, 4, 3, 'B', '9eb66247436180fe35595e50bfc652cbd1be0ffe'),     # YES
        ('Z', three('ALER_3B'), (31, 3, 46, 17), 0, 4, 3, 'C', 'ac9769300e32d13a6d1bcff460233eac8971dec5'),     # NO
        ('Z', three('NAME_1B'), (35, 1, 49, 15), 1, 4, 3, 'B', 'aea3330c92b7cabaac7d5072e061f4dd65f4b8bd'),     # END
        ('Z', three('NAME_2B'), (35, 1, 49, 15), 1, 4, 2, 'C', 'b8ac3e71c8062d21d9a716a9f111ec6d667f4827'),     # CANCEL
        ('Z', three('EXIT_0B'), (31, 1, 46, 15), 0, 8, 5, 'B', '844dec8a4f36760ad2804363ab4652902ccc08f1'),     # EXIT
        ('Y', three('EXIT_0B'), (31, 1, 46, 15), 0, 8, 5, 'B', '844dec8a4f36760ad2804363ab4652902ccc08f1'),
        ('Z', ['BATU_0B0'], (0, 0, 15, 15), 8, 12, 11, 'B', '2c4a0e1ddd662509d037d933d24b7106ee82f097'),       # "Push x to load."
        ('Y', ['BATU_0B0'], (0, 0, 15, 15), 8, 12, 11, 'B', '9645725032ec7d1fd687a638dee7110285bf6069'),
        ('Y', ['PRAC_3KA'], (0, 0, 12, 12), 6, 9, 8, 'Y', '5164bbb1ffe7f8601b85801541c88a79fd458ad5'),         # "press the triangle button."
        ('Y', ['PRAC_MAR'], (0, 0, 12, 12), 8, 12, 11, 'C', 'f45d6986f01959f4eddf594ac58d985e1c9f933d')]       # "Push the circle button."


def sha1(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def grow(m):
    """m and the dots round it, all eight ways"""
    o = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1): o |= np.roll(np.roll(m, dy, 0), dx, 1)
    return o


def shape(c, clear, letter, k):
    """the letter in place of the shape, in the middle: in the shape's outline (the one of its dots that touches the clear) and its fill"""
    v, n = np.unique(c[grow(c == clear) & (c != clear)], return_counts=True); edge = int(v[n.argmax()])
    fill = [int(x) for x in np.unique(c) if x not in (clear, edge)][0]
    m = np.pad(np.kron(np.array([[ch == '#' for ch in r] for r in BIG[letter].split()]), np.ones((k, k), bool)), 1)
    g = np.where(m, 2, np.where(grow(m), 1, 0)); h, w = g.shape; y, x = (c.shape[0] - h) // 2, (c.shape[1] - w) // 2
    c[:] = clear; s = c[y:y + h, x:x + w]; s[g == 1] = edge; s[g == 2] = fill


def disc(c, dot, core, edge, letter):
    """the letter in place of the symbol (its core and its edge), on the disc's dot, over the symbol's middle, in the core's"""
    s = (c == core) | (c == edge); ys, xs = np.nonzero(s); c[s] = dot
    g = np.array([[ch == '#' for ch in r] for r in SMALL[letter].split()]); h, w = g.shape
    y, x = int(round((ys.min() + ys.max() + 1) / 2 - h / 2)), int(round((xs.min() + xs.max() + 1) / 2 - w / 2)); c[y:y + h, x:x + w][g] = core


def names(path):
    """a PS1 archive's entries' names, every block's in order (arc.py's blocks())"""
    d = open(path, 'rb').read(); p = 0; out = []
    while p + 16 <= len(d):
        t, c, s, _ = struct.unpack_from('<iIII', d, p)
        if t == -1: return out
        out += [d[p + 20 + 20 * i:p + 36 + 20 * i].split(b'\0')[0].decode('latin1').rsplit('.', 1)[0] for i in range(c)]; p += 0x2000 + s * 2048
    sys.exit(f'buttons: {path} has no end block')


def pictures(b, nm):
    """{name: offset} of an ARC's pictures (its type 1 blocks), named by nm, and a name that is there twice left out"""
    n, = struct.unpack_from('>I', b, 4); at = 8 + 16 * n; k = 0; out = {}; seen = set()
    for t, c, _, sec in [struct.unpack_from('>4I', b, 8 + 16 * i) for i in range(n)]:
        o = sec * 2048
        for z in struct.unpack_from(f'>{c}I', b, at):
            if t == 1:
                if nm[k] in seen: out.pop(nm[k], None)
                else: out[nm[k]] = o
                seen.add(nm[k]); o += z
            k += 1
        at += 4 * c
    return out


def tim(b, o):
    """where the dots of the TIM at o are, and its width (in halfwords) and height: 4 bits a dot, big-endian halfwords, as arc.py writes"""
    f, = struct.unpack_from('>I', b, o + 4)
    if f != 8: sys.exit(f'buttons: the TIM at {o} is not 4 bits a dot with a palette ({f})')
    n, = struct.unpack_from('>I', b, o + 8); w, h = struct.unpack_from('>2H', b, o + 8 + n + 8)
    return o + 8 + n + 12, w, h


def main():
    iso, out = sys.argv[1:3]; files = {}; bad = []
    for s in '123567':
        f = files[f'S{s}.HD'] = bytearray(open(f'{out}/S{s}.HD', 'rb').read())
        p = np.frombuffer(bytes(f[32768:65536]), np.uint8).reshape(256, 128); d = np.stack([p >> 4, p & 15], -1).reshape(256, 256).copy()
        for (x0, y0, x1, y1), clear, letter, k, sha in HD:
            c = d[y0:y1 + 1, x0:x1 + 1]
            if sha1(c) != sha: bad.append(f'S{s}.HD at {x0},{y0}')
            shape(c, clear, letter, k)
        f[32768:65536] = (d[:, 0::2] << 4 | d[:, 1::2]).astype(np.uint8).tobytes()
    at = {}
    for kind, rows in ((disc, DISC), (shape, SHAPE)):
        for s, pics, (x0, y0, x1, y1), *how, sha in rows:
            a = f'S{s}.ARC'
            if a not in files: files[a] = bytearray(open(f'{out}/{a}', 'rb').read()); at[a] = pictures(files[a], names(f"{iso}/{SAME.get(s, f'S{s}/COMPO0{s}.INT')}"))
            for nm in pics:
                if nm not in at[a]: bad.append(f'{a} {nm} (not once in its PS1 archive)'); continue
                o, w, h = tim(files[a], at[a][nm]); v = np.frombuffer(bytes(files[a][o:o + 2 * w * h]), '>u2').reshape(h, w)
                d = np.stack([v & 15, v >> 4 & 15, v >> 8 & 15, v >> 12], -1).reshape(h, 4 * w).astype(np.uint8); c = d[y0:y1 + 1, x0:x1 + 1]
                if sha1(c) != sha: bad.append(f'{a} {nm}'); continue
                kind(c, *how); q = d.reshape(h, w, 4).astype(np.uint16)
                files[a][o:o + 2 * w * h] = (q[..., 0] | q[..., 1] << 4 | q[..., 2] << 8 | q[..., 3] << 12).astype('>u2').tobytes()
    if bad: sys.exit("buttons: not the PS1's (done already, or not the US disc?): " + ', '.join(bad))
    for n, f in files.items(): open(f'{out}/{n}', 'wb').write(f)
    print(f"buttons: the Saturn's in 6 HD files and {sum(len(r[1]) for r in DISC + SHAPE)} pictures of {len(files) - 6} archives")


if __name__ == '__main__': main()
