"""The study's models (view*/sSLOT/tight.pkl) rebuilt from the user's own PS1 disc and a recipe of figures derived once.

The recipe has, per model:
  - which TMD file of the stage's archive (S{s}/COMPO0{s}.INT) and which object in it gives the points and the faces;
  - patches to the faces' vertex numbers: (face, corner, vertex), always a vertex with the same coordinates as the disc's;
  - for a character caught bent, its points' differences from the disc's rest pose (rows and int16 x, y, z);
  - the pieces exactly as the study made them (their grids as bytes: every value fits).
Nothing of the disc's is in it: no points, no faces, no pictures.

  models.py export BUILD_P RECIPE    from a finished study (build-p/view, view-x), once, on our side
  models.py check ISO BUILD_P RECIPE rebuild every slot from the disc and compare with the study, field by field
"""
import gzip, os, pickle, struct, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/../conv')
import psx  # noqa: E402

SLOTS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (5, 6), (6, 7), (8, 9)]  # (study slot, disc stage)
VIEWS = ['view', 'view-x']


def entries(iso, s):
    """the stage archive's entries: (block type, name, bytes)"""
    d = open(f'{iso}/S{s}/COMPO0{s}.INT', 'rb').read(); p = 0; out = []
    while p + 16 <= len(d):
        t, c, sec, _ = struct.unpack_from('<iIII', d, p)
        if t not in (1, 2, 3): break
        q = p + 0x2000
        for i in range(c):
            z, = struct.unpack_from('<I', d, p + 16 + 20 * i)
            out.append((t, d[p + 20 + 20 * i:p + 36 + 20 * i].split(b'\0')[0].decode('latin1'), d[q:q + z])); q += z
        p += 0x2000 + sec * 2048
    return out


def objects(iso, s):
    """every object of every TMD file in the stage: {(file, object): (points, faces)}"""
    out = {}
    for t, nm, e in entries(iso, s):
        if t != 3 or e[:4] != b'\x41\0\0\0': continue
        for o in range(struct.unpack_from('<I', e, 8)[0]):
            vt, nv, _, _, pt, npr, _ = struct.unpack_from('<7I', e, 12 + 28 * o)
            V = np.frombuffer(e, '<i2', 4 * nv, 12 + vt).reshape(nv, 4)[:, :3].astype(np.int64)
            b = bytearray(); a = 12 + pt
            for _ in range(npr):  # as the capture has them: a run count of 1 in place of the first two bytes
                sz = 4 + e[a + 1] * 4; pr = bytearray(e[a:a + sz]); pr[0] = 1; pr[1] = 0; b += pr; a += sz
            try: F = [(list(f.v), f.uv, f.col, f.tp, f.cl) for f in psx.faces(bytes(b), npr)]
            except Exception: continue
            out[(nm, o)] = (V, F)
    return out


def pack_pieces(pieces):
    out = []
    for p in pieces:
        q = dict(p)
        for k in ('g', 'fine'):
            if q[k] is not None:
                q[k] = tuple(None if x is None else x if x.dtype == bool else (assert_byte(x), x.astype(np.uint8))[1] for x in q[k])
        out.append(q)
    return out


def assert_byte(x):
    if x.dtype != np.int64 or x.min() < 0 or x.max() > 255: raise SystemExit(f'models: a grid of {x.dtype} {x.min()}..{x.max()}')


def unpack_pieces(pieces):
    out = []
    for p in pieces:
        q = dict(p)
        for k in ('g', 'fine'):
            if q[k] is not None:
                q[k] = tuple(None if x is None else x if x.dtype == bool else x.astype(np.int64) for x in q[k])
        out.append(q)
    return out


def export_model(m, O):
    """the recipe of one study model: the disc object with the fewest patches"""
    mf = [(list(f[0]), f[1], f[2], f[3], f[4]) for f in m['faces']]; P = np.asarray(m['P'])
    if P.dtype != np.float64 or (P != np.round(P)).any(): raise SystemExit(f"models: {m['name']}: points not whole")
    P = P.astype(np.int64); best = None
    for k, (V, F) in O.items():
        if V.shape != P.shape or len(F) != len(mf): continue
        if any(a[1:] != b[1:] or len(a[0]) != len(b[0]) for a, b in zip(F, mf)): continue
        if m['rigid'] and not np.array_equal(V, P): continue
        pt = [(i, j, b[0][j]) for i, (a, b) in enumerate(zip(F, mf)) for j in range(len(a[0])) if a[0][j] != b[0][j]]
        if not all(np.array_equal(V[F[i][0][j]], V[v]) for i, j, v in pt): continue  # only to a point in the same place
        bent = np.flatnonzero((V != P).any(1))
        key = (len(pt), len(bent))
        if best is None or key < best[0]: best = (key, k, pt, bent, (P - V)[bent])
    if best is None: raise SystemExit(f"models: {m['name']}: no object on the disc has its faces")
    _, k, pt, bent, D = best
    if np.abs(D).max(initial=0) > 32767: raise SystemExit(f"models: {m['name']}: a difference past 16 bits")
    return dict(sum=m['sum'], name=m['name'], rigid=m['rigid'], tmd=k, patch=pt,
                bent=(bent.astype(np.int16), D.astype(np.int16)) if len(bent) else None, pieces=pack_pieces(m['pieces']))


def build_model(r, O):
    V, F = O[tuple(r['tmd'])]
    F = [(list(f[0]), f[1], f[2], f[3], f[4]) for f in F]
    for i, j, v in r['patch']: F[i][0][j] = v
    P = V.copy()
    if r['bent'] is not None: rows, D = r['bent']; P[rows.astype(np.int64)] += D.astype(np.int64)
    return dict(sum=r['sum'], name=r['name'], rigid=r['rigid'], P=P.astype(np.float64), faces=[tuple(f) for f in F], pieces=unpack_pieces(r['pieces']))


def load(iso, recipe):
    """{(view, slot): [model, ...]} as tight.pkl has them"""
    R = pickle.load(gzip.open(recipe, 'rb')); out = {}; cache = {}
    for (view, slot, s), models in R.items():
        if s not in cache: cache[s] = objects(iso, s)
        out[(view, slot)] = [build_model(r, cache[s]) for r in models]
    return out


def same(a, b, at=''):
    """equal in value and in type, all the way down; the first difference, or None"""
    if type(a) is not type(b): return f'{at}: {type(a).__name__} against {type(b).__name__}'
    if isinstance(a, np.ndarray):
        return None if a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b) else f'{at}: array {a.dtype}{a.shape} against {b.dtype}{b.shape}'
    if isinstance(a, dict):
        if list(a) != list(b): return f'{at}: keys {list(a)} against {list(b)}'
        for k in a:
            x = same(a[k], b[k], f'{at}.{k}')
            if x: return x
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b): return f'{at}: length {len(a)} against {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            z = same(x, y, f'{at}[{i}]')
            if z: return z
        return None
    return None if a == b else f'{at}: {a!r} against {b!r}'


def main():
    cmd = sys.argv[1]
    if cmd == 'export':
        bp, recipe = sys.argv[2:4]; iso = bp + '/decomp/iso'; R = {}; cache = {}
        for view in VIEWS:
            for slot, s in SLOTS:
                p = f'{bp}/{view}/s{slot}/tight.pkl'
                if not os.path.exists(p): continue
                if s not in cache: cache[s] = objects(iso, s)
                R[(view, slot, s)] = [export_model(m, cache[s]) for m in pickle.load(open(p, 'rb'))]
                rs = R[(view, slot, s)]
                print(f'{view} s{slot}: {len(rs)} models, {sum(len(r["patch"]) for r in rs)} patches, {sum(r["bent"] is not None for r in rs)} bent')
        os.makedirs(os.path.dirname(os.path.abspath(recipe)), exist_ok=True)
        with gzip.GzipFile(recipe, 'wb', mtime=0) as f: pickle.dump(R, f, protocol=4)
        print(recipe, os.path.getsize(recipe) // 1024, 'KB')
    elif cmd == 'check':
        iso, bp, recipe = sys.argv[2:5]; bad = 0
        for (view, slot), K in load(iso, recipe).items():
            T = pickle.load(open(f'{bp}/{view}/s{slot}/tight.pkl', 'rb')); x = same(K, T, f'{view}/s{slot}')
            print(x or f'{view}/s{slot}: {len(K)} models the same'); bad += bool(x)
        sys.exit(1 if bad else 0)
    else: sys.exit(__doc__)


if __name__ == '__main__': main()
