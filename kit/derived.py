"""What conv/quads.py takes from the study and the captures (quads.study), kept in a recipe and rebuilt from the user's own PS1 disc.

Per stage the recipe has the models (models.py: a TMD object of the stage archive, vertex patches, a bent character's differences, the
pieces), their sizes, which pieces turn, the study's names, the places the game loads pictures into and the states they were seen in
together (Mouths), the bending models' names and pose boxes; and for what the game's own loads put in video RAM, and the palettes it
changes during a song, only where the same bytes lie on the disc (file, offset, length, CRC-32). No disc bytes are in it.

  derived.py export BUILD_P RECIPE     once, on our side, from the finished study and captures
  derived.py check ISO BUILD_P RECIPE  every stage from the disc and the recipe against the study's, value by value
quads.py takes the recipe in place of the study: quads.py ISO RECIPE OUT STAGE SLOT
"""
import glob, gzip, os, pickle, sys, zlib
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, H + '/../conv', H + '/../study']
import models  # noqa: E402

STAGES = [('0', '0'), ('1', '1'), ('2', '2'), ('3', '3'), ('5', '4'), ('6', '5'), ('7', '6'), ('9', '8')]  # (disc stage, study slot)


def disc_files(iso):
    """the disc's files a reference may point into, in a fixed order (not the streams)"""
    fs = sorted(os.path.relpath(f, iso) for f in glob.glob(iso + '/**/*', recursive=True) if os.path.isfile(f))
    return [f for f in fs if not f.upper().endswith(('.STR', '.XA', '.XA1', '.XA2'))]


class Finder:
    def __init__(f, iso): f.iso = iso; f.d = {n: open(f'{iso}/{n}', 'rb').read() for n in disc_files(iso)}

    def ref(f, b):
        for n, d in f.d.items():
            a = d.find(b)
            if a >= 0: return (n, a, len(b), zlib.crc32(b))
        raise SystemExit(f'derived: {len(b)} bytes not on the disc')


def fetch(iso, r, cache={}):
    n, a, z, c = r
    if n not in cache: cache[n] = open(f'{iso}/{n}', 'rb').read()
    b = cache[n][a:a + z]
    if len(b) != z or zlib.crc32(b) != c: raise SystemExit(f'derived: {n} at {a}: not the bytes expected (another disc, or a bad copy?)')
    return b


def export_stage(iso, view, s, slot, find):
    import quads
    vr = quads.images(iso, s); before = vr.copy(); S = quads.study(iso, view, s, slot, vr); O = models.objects(iso, int(s))
    rec = []
    for x, y, w, h in quads.PICTURES[s]:
        if not (vr[y:y + h, x:x + w] == before[y:y + h, x:x + w]).all():
            rec.append(((x, y, w, h), [find.ref(vr[y + j, x:x + w].astype('<u2').tobytes()) for j in range(h)]))
    ver = [(k, [find.ref(v.astype('<u2').tobytes()) for v in L[1:]]) for k, L in S['ver'].items()]
    for k, L in S['ver'].items():  # the first: what the disc's pictures put there
        if L[0].tobytes() != vr[k[1], k[0]:k[0] + 16].tobytes(): raise SystemExit(f'derived: S{s} palette at {k}: the first is not the disc\'s')
    K = S['K']; nm = {m['sum']: S['nm'][m['sum']] for m in K if m['sum'] in S['nm']}
    want = {nm.get(m['sum']) or m['name'] for m in K if not m['rigid']}
    return dict(models=[models.export_model(m, O) for m in K], Z=S['Z'], pairs=S['pairs'], names=S['names'], rec=rec, ver=ver,
                used=sorted(S['M'].used), seen=S['M'].seen, nm=nm, pose={k: v for k, v in S['pose'].items() if k in want})


def load(iso, recipe, s, slot, vr, cache={}):
    """quads.study's answer from the disc and the recipe; fills vr as the captures did"""
    from mouths import Mouths
    if recipe not in cache: cache[recipe] = pickle.load(gzip.open(recipe, 'rb'))
    r = cache[recipe][s]; O = models.objects(iso, int(s))
    for (x, y, w, h), rows in r['rec']:
        for j, ref in enumerate(rows): vr[y + j, x:x + w] = np.frombuffer(fetch(iso, ref), '<u2')
    ver = {k: [np.frombuffer(vr[k[1], k[0]:k[0] + 16].astype('<u2').tobytes(), '<u2')] + [np.frombuffer(fetch(iso, ref), '<u2') for ref in refs] for k, refs in r['ver']}
    return dict(K=[models.build_model(m, O) for m in r['models']], Z=r['Z'], pairs=r['pairs'], names=r['names'],
                M=Mouths(iso, None, s, slot, given=(r['used'], r['seen'])), ver=ver, nm=r['nm'], pose=r['pose'])


def main():
    cmd = sys.argv[1]
    if cmd == 'export':
        bp, recipe = sys.argv[2:4]; iso = bp + '/decomp/iso'; find = Finder(iso); R = {}
        for s, slot in STAGES:
            R[s] = r = export_stage(iso, bp + '/view', s, slot, find)
            print(f'S{s}: {len(r["models"])} models, {sum(len(m["patch"]) for m in r["models"])} patches, {sum(m["bent"] is not None for m in r["models"])} bent, '
                  f'{sum(len(x[1]) for x in r["rec"])} rows and {sum(len(x[1]) for x in r["ver"])} palettes by reference, {len(r["used"])} places, {len(r["seen"])} states', flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(recipe)), exist_ok=True)
        with gzip.GzipFile(recipe, 'wb', mtime=0) as f: pickle.dump(R, f, protocol=4)
        print(recipe, os.path.getsize(recipe) // 1024, 'KB')
    elif cmd == 'check':
        import quads
        iso, bp, recipe = sys.argv[2:5]; bad = 0
        for s, slot in STAGES:
            v1 = quads.images(iso, s); v2 = v1.copy(); a = quads.study(iso, bp + '/view', s, slot, v1); b = load(iso, recipe, s, slot, v2)
            diff = None if np.array_equal(v1, v2) else 'video RAM'
            for k in ('K', 'Z', 'pairs', 'names', 'ver'):
                diff = diff or models.same(b[k], a[k], k)
            for m in a['K']:  # (the recipe keeps the names of the stage's own models only: quads.py looks up no others)
                if a['nm'].get(m['sum']) != b['nm'].get(m['sum']): diff = diff or f"nm {m['name']}"
            if not diff:
                if set(a['M'].used) != b['M'].used or a['M'].seen != b['M'].seen or a['M'].tims != b['M'].tims or a['M'].places != b['M'].places: diff = 'Mouths'
                for m in a['K']:
                    un = a['nm'].get(m['sum']) or m['name']
                    if not m['rigid'] and (un in a['pose']) != (un in b['pose']) or un in a['pose'] and not m['rigid'] and not np.array_equal(a['pose'][un], b['pose'][un]): diff = f'pose {un}'
            print(f'S{s}:', diff or 'the same'); bad += bool(diff)
        sys.exit(1 if bad else 0)
    else: sys.exit(__doc__)


if __name__ == '__main__': main()
