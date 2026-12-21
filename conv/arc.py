#!/usr/bin/env python3
"""The stages' archives (Sn/COMPOnn.INT) for the Saturn. usage: arc.py <iso dir> <out dir> [stage ...]
Writes <out>/Sn.ARC, big-endian: the same entries in the same order at the same sizes (the game finds them by their place in its
loading heap), every number turned at the width the game's C reads it. Each format must account for all of its file, or this stops.
  ARC  'PARC', blocks; a block: type (1 pictures, 2 sounds, 3 data), entries, bytes, sector of its first byte; then for every
       block its entries' sizes. Blocks start on a sector. Sound banks keep their sizes only (the sound is converted elsewhere)."""
import sys,os,struct,collections,zlib
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import psx
SEC=2048
class Bad(Exception): pass
class R:
    """a file read at the widths given; whatever is read is written back big-endian"""
    def __init__(s,b): s.b=b; s.o=bytearray(len(b)); s.p=0; s.n=0
    def _(s,f,k,at):
        n=struct.calcsize('<'+f)*k; q=s.p if at is None else at
        if q+n>len(s.b): raise Bad(f'{k} {f} at {q} pass the end ({len(s.b)})')
        v=struct.unpack_from(f'<{k}{f}',s.b,q); struct.pack_into(f'>{k}{f}',s.o,q,*v); s.n+=n
        if at is None: s.p+=n
        return v
    def w(s,k=1,at=None): return s._('I',k,at)
    def h(s,k=1,at=None): return s._('H',k,at)
    def end(s,pad=7):
        r=s.b[s.p:]
        if len(r)>pad or any(r): raise Bad(f'{len(r)} bytes left at {s.p}, zero: {not any(r)}')
        s.n+=len(r); s.p=len(s.b)
def tod(r):
    """Tod_Open, Tod_ApplyFrame, func_80028054"""
    r.w(); n,=r.w()
    for _ in range(n):
        size,count=r.h(2); r.w(); at=r.p
        for _ in range(count):
            h,=r.w(); e=r.p+4*((h>>24)-1); t,f=h>>16&15,h>>20&15
            if t==1:
                if f&2: r.w(3)
                if f&4: r.h(4)
                if f&8: r.w(3)
            elif t==4: r.h(10); r.w(3)
            elif t==0: r.w(2)
            elif e>r.p: r.w((e-r.p)//4)
            if r.p>e: raise Bad(f'packet type {t} longer than its size')
            if r.p<e:
                if t in(0,1,4): raise Bad(f'packet type {t}, flags {f}: {e-r.p} bytes unread')
        if r.p!=at+4*(size-2): raise Bad('frame size')
    r.end()
def vdf(r): # func_800137BC
    for _ in range(r.w()[0]): _,_,n=r.w(3); r.h(4*n)
    r.end()
def dat(r): # Mime_InitKeys
    for _ in range(r.h()[0]): r.h(r.h()[0])
    r.end()
def bez(r): # func_800127F0
    for _ in range(r.w()[0]): r.h(6); r.w()
    r.end()
def tim(r): # GsGetTimInfo; pixels stay 16-bit words
    r.w(); f,=r.w()
    for _ in range(2 if f&8 else 1): n,=r.w(); r.h(4); r.h((n-12)//2)
    r.end()
def tmd(r):
    """func_80013650, func_8001371C, GsMapModelingData: header, parts, vertices, normals. The faces are not read by the game's C"""
    r.w(2); n,=r.w(); base=r.p; T=[r.w(7) for _ in range(n)]
    for vt,nv,nt,nn,pt,np_,sc in T:
        r.h(4*nv,base+vt); r.h(4*nn,base+nt)
    at=12+28*n; spans=sorted([(base+vt,8*nv) for vt,nv,*_ in T]+[(base+t[2],8*t[3]) for t in T if t[3]])
    for a,l in spans:
        if a<at: raise Bad('parts overlap')
        at=a+l
    F=len(r.b)-r.n; lo=min([base+t[4] for t in T if t[5]],default=base)
    if any(base+t[4]+4*t[5]>len(r.b) for t in T) or lo<12+28*n: raise Bad('faces outside')
    # in place of the faces' offset, the model's name: that of the first file in the stage with the same faces (names(), as the study's)
    for i,nm in enumerate(r.names): struct.pack_into('>I',r.o,base+28*i+16,zlib.crc32(nm.encode()))
    r.n+=F; r.p=len(r.b) # (the faces themselves: zero)
# files with more in them than the game reads, and why
EXTRA={('2','HANDLE.TIM'):32} # a 64th row of 16 words; its header says 63 rows
def names(seen,nm,e):
    P=list(psx.prims(e)); n,=struct.unpack_from('<I',e,8); out=[]
    for o in range(n):
        k=psx.key([(tuple(x['v']),tuple(x['uv']) if x['t'] else None,tuple(x['col'])) for x in P if x['o']==o]); out.append(seen.setdefault(k,nm[:-4]+('' if n==1 else '.%d'%o)))
    return out
KIND=dict(TOD=tod,VDF=vdf,DAT=dat,BEZ=bez,TIM=tim,TMD=tmd)
def blocks(d):
    p=0
    while p+16<=len(d):
        t,c,s,_=struct.unpack_from('<iIII',d,p)
        if t==-1: return
        if t not in(1,2,3): raise Bad(f'block type {t} at {p}')
        E=[]; q=p+0x2000
        for i in range(c): sz,=struct.unpack_from('<I',d,p+16+20*i); E.append((d[p+20+20*i:p+36+20*i].split(b'\0')[0].decode('latin1'),d[q:q+sz])); q+=sz
        if q>p+0x2000+s*SEC: raise Bad('entries pass their block')
        yield t,E,s*SEC; p+=0x2000+s*SEC
    raise Bad('no end block')
SAME=dict(C='S0/COMMON.INT',Y='S0/YCOMPO.INT',Z='S0/ZCOMPO.INT') # the same in every directory
def main():
    iso,out=sys.argv[1:3]; S=sys.argv[3:] or list('012356789'); os.makedirs(out,exist_ok=True); N=collections.Counter()
    for s in S:
        d=open(f'{iso}/'+SAME.get(s,f'S{s}/COMPO0{s}.INT'),'rb').read(); B=[]; seen={}
        for t,E,n in blocks(d):
            body=b''
            for nm,e in E:
                if t==2: continue
                k='TIM' if t==1 else nm.split('.')[-1]; x=EXTRA.get((s,nm),0); r=R(e[:len(e)-x])
                if k=='TMD': r.names=names(seen,nm,e)
                try:
                    if k not in KIND: raise Bad('unknown kind')
                    KIND[k](r)
                    if r.n+x!=len(e): raise Bad(f'{r.n} of {len(e)} bytes accounted for')
                except (Bad,struct.error) as x: sys.exit(f'arc: S{s} {nm}: {x}')
                body+=bytes(r.o)+bytes(x); N[k]+=1
            B.append((t,[len(e) for _,e in E],body))
        head=4+4+sum(16+4*len(z) for _,z,_ in B); sec=(head+SEC-1)//SEC; H=b'PARC'+struct.pack('>I',len(B)); Z=b''; D=b''
        for t,z,b in B: H+=struct.pack('>4I',t,len(z),len(b),sec+len(D)//SEC); Z+=struct.pack(f'>{len(z)}I',*z); D+=b+b'\0'*(-len(b)%SEC)
        open(f'{out}/S{s}.ARC','wb').write((H+Z).ljust(sec*SEC,b'\0')+D)
        print(f'S{s}: {sum(len(z) for _,z,_ in B)} entries, {(sec*SEC+len(D))//1024} KB')
    print('all bytes accounted for:',dict(N))
main()
