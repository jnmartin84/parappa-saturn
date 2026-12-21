#!/usr/bin/env python3
"""The Saturn disc from your own PS1 disc and the prebuilt program: no compiler, no emulator.

  make_disc.py DISC [--no-films] [--ps1-buttons] [--out DIR] [--prebuilt DIR]

DISC        your US PS1 disc: its .bin (MODE2/2352, checked by SHA-1) or its .cue
--no-films  leave out the films (the longest step)
--ps1-buttons
            keep the PS1's buttons on the pictures (square, cross, circle, triangle): else the Saturn's, A, B, C, Y (conv/buttons.py)
--out       where it all goes (default: out/ beside kit/): ps1/, cd/, films/, program/, parappa.iso and parappa.cue
--prebuilt  the prebuilt program (default: prebuilt/ beside kit/): A.BIN and S*.OVL (their text zeroed), text.json, SNDDRV.BIN,
            IP.BIN, ABS.TXT, BIB.TXT, CPY.TXT

Needs Python 3.10 or later with requirements.txt's packages (README.md: the venv) and ffmpeg (the films).
"""
import hashlib, os, shutil, subprocess, sys, time

H = os.path.dirname(os.path.abspath(__file__)); T = os.path.dirname(H); PY = sys.executable
sys.path[:0] = [T + '/music']
DISC_SHA1 = '181e2efd2a29c028b28e52ac7827ef7a172ca8b4'  # tools/saturn/pipeline.py
STAGES = '0 C Y Z 1 2 3 5 6 7 9'.split()                # the archives (C, Y, Z: S0's shared ones)
QUADS = [('0', '0'), ('1', '1'), ('2', '2'), ('3', '3'), ('5', '4'), ('6', '5'), ('7', '6'), ('9', '8')]  # (disc stage, study slot)
SONGS = '1 2 3 5 6 7 9'.split()
PREBUILT = ['A.BIN'] + [f'S{n}.OVL' for n in '01235679'] + ['text.json', 'SNDDRV.BIN', 'IP.BIN', 'ABS.TXT', 'BIB.TXT', 'CPY.TXT']
t0 = time.time()


def say(*a): print(f'[{time.time() - t0:6.0f} s]', *a, flush=True)


def run(*a): subprocess.run([PY, *map(str, a)], check=True, stdout=subprocess.DEVNULL)


def songs(disc, cd):
    """mksong.py, in Python: each stage's song from Sn/STAGEn.XA1"""
    import struct, xa2mus
    F = open(disc, 'rb')
    def raw(lba): F.seek(lba * 2352); return F.read(2352)
    def form1(lba): return raw(lba)[24:24 + 2048]
    def entries(lba, size):
        for i in range((size + 2047) // 2048):
            d, p = form1(lba + i), 0
            while p < 2048 and d[p]:
                n = d[p + 32]
                yield d[p + 33:p + 33 + n].decode('latin1').split(';')[0], struct.unpack_from('<I', d, p + 2)[0], struct.unpack_from('<I', d, p + 10)[0]
                p += d[p]
    def find(path):
        r = form1(16)[156:190]; at = struct.unpack_from('<I', r, 2)[0], struct.unpack_from('<I', r, 10)[0]
        for part in path.split('/'): at = {n: (l, s) for n, l, s in entries(*at)}[part]
        return at
    for s in SONGS:
        lba, size = find(f'S{s}/STAGE{s}.XA1')
        chans = sorted({raw(lba + i)[17] for i in range(256) if raw(lba + i)[18] & 4})
        xa2mus.songmono(disc, lba, size // 2048, f'{cd}/S{s}.MUS.new', chans, say=lambda *_: None); os.replace(f'{cd}/S{s}.MUS.new', f'{cd}/S{s}.MUS')
        say(f'  song S{s}')


def options():
    """DISC, then --no-films, --ps1-buttons, --out DIR, --prebuilt DIR in any order"""
    a, o, i = [], {'out': T + '/out', 'prebuilt': T + '/prebuilt', 'films': True, 'buttons': True}, 1
    while i < len(sys.argv):
        x = sys.argv[i]
        if x == '--no-films': o['films'] = False
        elif x == '--ps1-buttons': o['buttons'] = False
        elif x in ('--out', '--prebuilt') and i + 1 < len(sys.argv): o[x[2:]] = sys.argv[i + 1]; i += 1
        elif x.startswith('-'): sys.exit(__doc__)
        else: a.append(x)
        i += 1
    if len(a) != 1: sys.exit(__doc__)
    return a[0], os.path.abspath(o['out']), os.path.abspath(o['prebuilt']), o['films'], o['buttons']


def bin_of(path):
    """the .bin a .cue names (its first FILE), else the path itself"""
    if not path.lower().endswith('.cue'): return path
    for line in open(path, encoding='latin1'):
        if line.strip().upper().startswith('FILE'):
            q = line.split('"')
            name = q[1] if len(q) > 2 else line.split()[1]
            return os.path.join(os.path.dirname(path), name)
    sys.exit(f'make_disc: {path} names no FILE')


def main():
    if sys.version_info < (3, 10): sys.exit('make_disc: needs Python 3.10 or later (README.md)')
    try: import numpy, PIL, networkx  # noqa: F401  (the converters' packages)
    except ImportError as e: sys.exit(f"make_disc: {e.name} is missing: run this with the venv's Python, after its setup (README.md)")
    d, out, pre, films, buttons = options(); disc = os.path.abspath(bin_of(d))
    if not os.path.isfile(disc): sys.exit(f'make_disc: no such disc image: {disc}')
    miss = [f for f in PREBUILT if not os.path.exists(f'{pre}/{f}')]
    if miss: sys.exit(f'make_disc: the prebuilt program is not complete: {pre} has no ' + ', '.join(miss))
    if films and not shutil.which('ffmpeg'): sys.exit('make_disc: the films need ffmpeg on the PATH (README.md), or --no-films to leave them out')
    say('checking the PS1 disc')
    h = hashlib.sha1()
    with open(disc, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    if h.hexdigest() != DISC_SHA1: sys.exit(f'make_disc: {disc} is not the US disc this is made for (SHA-1 {h.hexdigest()}, wants {DISC_SHA1})')
    ps1, cd = out + '/ps1', out + '/cd'
    if not os.path.exists(ps1 + '/SCUS_941.83'):
        say('extracting the PS1 disc'); shutil.rmtree(ps1, ignore_errors=True); run(H + '/extract_disc.py', disc, ps1)
    shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
    say('archives'); run(T + '/conv/arc.py', ps1, cd, *STAGES)
    say('models'); R = H + '/recipe.pkl.gz'
    for s, slot in QUADS: run(T + '/conv/quads.py', ps1, R, cd, s, slot)
    run(T + '/conv/road.py', ps1, R, cd)
    say('pictures'); run(T + '/conv/drops.py', ps1, cd); run(T + '/conv/tv.py', ps1, cd)
    for v in ('1', '2'): run(T + '/conv/view.py', ps1, cd, v)
    run(T + '/conv/hud2d.py', ps1, cd, *SONGS)
    if buttons: run(T + '/conv/buttons.py', ps1, cd)
    say('sounds'); run(T + '/music/mksfx.py', ps1, cd, *SONGS, '0', 'C', 'Y', 'Z')
    say('songs (S9, in stereo, takes about 5 minutes)'); songs(disc, cd)
    if films:
        say('films (ffmpeg; the longest step)'); run(T + '/movie/mkfilm.py', disc, out + '/films')
        for f in sorted(os.listdir(out + '/films')):
            if f.endswith('.FLM'): shutil.copy(f'{out}/films/{f}', cd)
    say('the program, its text from the PS1 disc'); prog = out + '/program'; shutil.rmtree(prog, ignore_errors=True)
    run(H + '/text.py', 'fill', pre + '/text.json', ps1, pre, prog)
    for f in sorted(os.listdir(prog)):
        if f.endswith('.OVL'): shutil.copy(f'{prog}/{f}', cd)
    shutil.copy(pre + '/SNDDRV.BIN', cd)
    say('sums'); run(T + '/conv/sums.py', cd)  # (before A.BIN and the three TXT files, as on the developer's build: they have no sums)
    shutil.copy(prog + '/A.BIN', cd)
    for f in ('ABS.TXT', 'BIB.TXT', 'CPY.TXT'): shutil.copy(f'{pre}/{f}', cd)
    say('disc image'); run(T + '/conv/mkiso.py', cd, pre + '/IP.BIN', out + '/parappa.iso')
    say(f'done, {len(os.listdir(cd))} files. The Saturn disc:')
    print(f'  {out}{os.sep}parappa.cue', f'  {out}{os.sep}parappa.iso', sep='\n')


if __name__ == '__main__': main()
