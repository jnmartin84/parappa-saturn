"""What the converters need of the PS1's data, in one place (tools/saturn's study modules take it from here too):
the GPU's texels (look, c555), the capture's primitives (faces, key, face_key), a TMD's primitives (prims), video RAM logs (logs)
and the textures' shrinking (down: whole numbers, ties as kit/ties.json.gz has them). Standard library and numpy only."""
import collections, gzip, hashlib, json, os, struct
import numpy as np

def look(vr,tp,cl,u,v):
    """texels of a page through a palette: 0xFFFF-style 15-bit words"""
    px,py=(tp&15)*64,(tp>>4&1)*256; d=tp>>7&3; u=u&255; v=v&255; cx,cy=(cl&63)*16,cl>>6&511
    if d==0: w=vr[(py+v)&511,(px+(u>>2))&1023]; return vr[cy,(cx+((w>>((u&3)*4))&15))&1023]
    if d==1: w=vr[(py+v)&511,(px+(u>>1))&1023]; return vr[cy,(cx+((w>>((u&1)*8))&255))&1023]
    return vr[(py+v)&511,(px+u)&1023]
def c555(w): return np.stack([(w&31)*255/31,(w>>5&31)*255/31,(w>>10&31)*255/31],-1)

LAY=[(16,3,0,1,0,4,(10,12,14)),(24,3,1,0,4,0,(18,20,22)),(20,4,0,1,0,4,(10,12,14,16)),(32,4,1,0,4,0,(22,24,26,28)),
(20,3,0,1,0,4,(10,14,18)),(28,3,1,0,4,0,(18,22,26)),(24,4,0,1,0,4,(10,14,18,22)),(36,4,1,0,4,0,(22,26,30,34)),
(16,3,0,1,0,4,(8,10,12)),(28,3,1,1,4,16,(20,22,24)),(16,4,0,1,0,4,(8,10,12,14)),(32,4,1,1,4,20,(24,26,28,30)),
(24,3,0,3,0,4,(16,18,20)),(36,3,1,3,4,16,(28,30,32)),(28,4,0,4,0,4,(20,22,24,26)),(44,4,1,4,4,20,(36,38,40,42))]
class Face:
    __slots__='v uv col tp cl semi idx'.split()     # v: vertex indices; uv None when untextured; col: 0xBBGGRR a corner
def faces(b,n):
    out=[];p=0
    while n>0:
        c=b[p]|b[p+1]<<8; mode=b[p+3]&0xFD; k=mode-0x20; L=LAY[(k&1)*8+(k>>2&1)+(k>>3&1)*2+(k>>4&1)*4]; n-=c
        for _ in range(c):
            size,nv,tex,nc,uo,ro,vo=L; f=Face(); u16=lambda o:b[p+o]|b[p+o+1]<<8
            f.v=[u16(o) for o in vo]; f.semi=bool(b[p+3]&2); f.idx=len(out)
            f.col=[(b[p+ro+(4*i if nc>1 else 0)]|b[p+ro+(4*i if nc>1 else 0)+1]<<8|b[p+ro+(4*i if nc>1 else 0)+2]<<16) if nc else 0x808080 for i in range(nv)]
            f.uv=[(b[p+uo+4*i],b[p+uo+4*i+1]) for i in range(nv)] if tex else None
            f.cl=u16(uo+2) if tex else 0; f.tp=u16(uo+6)&0x1FF if tex else 0
            out.append(f); p+=size
    return out
def key(L): return hash(tuple(sorted(map(repr,L))))
# with the colours: files of one shape whose colours differ are other models (stage 4's PA_FUTA was taken for CH_FUTA, the chicken's oven lid
# drawn over PaRappa's; stage 2's GAS_MU, stage 3's PA_SIKI the same). conv/arc.py makes the same key
# colours=False: as the study had it before (convert.py): with them its stage 3 and stage 5 change too, which the owner has not seen
def face_key(F,colours=True): return key([(tuple(f.v),tuple(f.uv) if f.uv else None)+((tuple(f.col),) if colours else ()) for f in F])

def prims(e):
    n,=struct.unpack_from('<I',e,8)
    for o in range(n):
        vt,nv,nt,nn,pt,np,sc=struct.unpack_from('<7I',e,12+28*o)
        V=[struct.unpack_from('<3h',e,12+vt+8*j) for j in range(nv)]; a=12+pt
        for j in range(np):
            ol,il,fl,mo=e[a:a+4]; w=struct.unpack_from('<%dI'%il,e,a+4); a+=4+4*il
            k=4 if mo&8 else 3; g=bool(mo&16); t=bool(mo&4); nl=fl&1; i=0; uv=[None]*k; mat=0
            if t: uv=[(x&255,x>>8&255) for x in w[:k]]; mat=(w[0]>>16,w[1]>>16); i=k
            h=[]
            if nl:
                nc=k if g else 1; col=[w[i+c]&0xffffff for c in range(nc)]*(1 if g else k); i+=nc
                for x in w[i:]: h+=[x&0xffff,x>>16]
                vs=h[:k]; ns=None
            else:
                if t: col=[0x808080]*k
                else:
                    nc=k if fl&4 else 1; col=[w[i+c]&0xffffff for c in range(nc)]*(1 if fl&4 else k); i+=nc
                for x in w[i:]: h+=[x&0xffff,x>>16]
                if g: ns=h[0:2*k:2]; vs=h[1:2*k:2]
                else: ns=[h[0]]*k; vs=h[1:1+k]
            if max(vs)>=nv: raise ValueError('vertex index')
            yield dict(o=o,k=k,g=g,t=t,nl=nl,ab=bool(mo&2),ds=bool(fl&2),v=vs,p=[V[x] for x in vs],uv=uv,col=col,mat=mat,
                       nrm=ns,flatcol=len(set(col))==1)

def logs(paths):
    S=collections.defaultdict(list)
    for p in paths:
        g=gzip.open(p,'rb'); D={}; cur=None
        while True:
            h=g.read(8)
            if len(h)<8: break
            n,=struct.unpack('<I',h[4:]); b=g.read(n)
            if h[:4]==b'SNAP': f,s=struct.unpack_from('<2i',b); cur=(np.frombuffer(b,'<u2',offset=8).reshape(512,1024).copy(),[]); S[s].append(cur)
            elif h[:4]==b'DATA': D[struct.unpack_from('<I',b)[0]]=np.frombuffer(b,'<u2',offset=4)
            else:
                f,s,x,y,w,hh,how,c=struct.unpack('<7iI',b); cur[1].append((f,x,y,w,hh,how,D[c].reshape(hh,w)))
    return S

TIES_FILE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','kit','ties.json.gz'); TIES=None
def box(n,m):
    """m cells averaging n texels: weights by overlap (m >= n: the nearest texel), as whole numbers, and what each row adds up to
    (the overlaps in 1/m of a texel)"""
    i=np.arange(m)[:,None]; k=np.arange(n)[None]
    if m>=n: return (k==np.minimum(n-1,(2*i+1)*n//(2*m))).astype(np.int64),1
    return np.clip(np.minimum((i+1)*n,(k+1)*m)-np.maximum(i*n,k*m),0,None).astype(np.int64),n
def tie_key(a,W,H):
    """a picture and the size it goes to, for the ties table"""
    return hashlib.sha1(a.astype('<u2').tobytes()+f'{a.shape[0]},{a.shape[1]},{W},{H}'.encode()).hexdigest()[:16]
def ties():
    global TIES
    if TIES is None: TIES=json.load(gzip.open(TIES_FILE,'rt')) if os.path.exists(TIES_FILE) else {}
    return TIES
def down(a,W,H,table=True):
    """a picture of 15-bit words at W x H: coverage decides the holes, the mean colour the nearest of the picture's own colours.
    In whole numbers (numpy's integer products do not go through BLAS): the same on every machine. The mean is s/al; the nearest
    colour p has the least sum of (s - al p)^2; 5-bit or 8-bit colour ranks them alike. Exact ties (two colours as near, or
    coverage exactly half) are common: the first colour and a texel win, except where kit/ties.json.gz says how the build the
    owner tested had them (down_float on macOS; kit/ties.py): there, for this picture, texel (row, column) is that colour of
    the picture's own, in order (-1: a hole). Only a tie can be changed so."""
    if a.shape==(H,W): return a
    (y,sy),(x,sx)=box(a.shape[0],H),box(a.shape[1],W); on=(a!=0).astype(np.int64); al=y@on@x.T
    pal=np.unique(a[a!=0]); out=np.zeros((H,W),np.uint16)
    if not len(pal): return out
    five=lambda w:np.stack([w.astype(np.int64)>>s_&31 for s_ in(0,5,10)],-1)
    c=five(a)*on[...,None]; s=np.stack([y@c[...,k]@x.T for k in range(3)],-1)
    d=((s[:,:,None]-al[:,:,None,None]*five(pal)[None,None])**2).sum(-1); i=d.argmin(-1); keep=2*al>=sy*sx
    for r,x_,j in (ties().get(tie_key(a,W,H),()) if table else ()):
        half=2*al[r,x_]==sy*sx
        if not (half if j<0 else keep[r,x_] and j<len(pal) and d[r,x_,j]==d[r,x_].min() and (half or (d[r,x_]==d[r,x_].min()).sum()>1)):
            raise ValueError(f'kit/ties.json.gz: texel {r},{x_} of picture {tie_key(a,W,H)} is no tie')
        keep[r,x_]=j>=0; i[r,x_]=max(j,0)
    return np.where(keep,pal[i],0).astype(np.uint16)
