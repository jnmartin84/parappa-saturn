#!/usr/bin/env python3
"""A stage's models as VDP1 quads with the small textures. usage: quads.py <iso dir> <view dir> <out dir> STAGE SLOT
From the study's tight pieces (view/sSLOT/tight.pkl, sizes.pkl); the pictures from the disc's own images, as the stage loads them.
  Sn.QD, big-endian: 'PAQD', models, textures, palettes, offsets of: models, textures, palettes, texture bytes
  model    name (crc32 of it, as conv/arc.py), pieces, vertices (those used: numbered anew), offset of its pieces, offset of its blends,
           offset of the vertices' numbers in the game's model (x 8), a ball round it: centre x y z, radius; the highest bit of the vertices' offset: it bends, the ball is round
           all its poses in the capture and 1.4 times that
  piece    4 corners (a vertex; from the model's number of vertices on, a blend), texture (0xFFFF none; 0xFFFE a pane: VDP2 is seen there; 0xFFFD none, and cut at the screen's edge), colour
           (with a texture: 0 or where the list of the game's triangles it was made from is: how many, then three vertices each, seen from the side it is), 0 or where its list is (halfwords from the model's blends): how many,
           then the pieces before it that it lies flat upon (convert.py's over); it is drawn after those;
           0 or the height from which the PS1 does not draw it
  blends   how many; each: its vertices' count, then vertex and weight (4096 = 1) pairs
  texture  offset in the bytes / 8 (its first row in a picture), width / 8 << 8 | height, palette, VDP1's DIR bits (16: left for right)
Then (offset, bytes: header words 8 and 9) the pictures that change, mouths.py: places, files, textures; a file's number in the archive, its
place and which picture of it; a texture, its places, and for each state of them its offset and palette. Words 10 and 11: the
same for the cartridge, where a state's offset is in 32 bytes there.
Not yet: more than 15 colours (reduced), quads before the camera."""
import sys,os,struct,pickle,collections,zlib,json
import numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H+'/../study',H]
from psx import look,c555,down
from mouths import Mouths
PICTURES={} # by stage: the places of the pictures only the files of type 3 have (the game loads those itself)
def images(iso,s):
    """the PS1's video RAM after the stage's pictures, in the archive's order (func_8001AE7C)"""
    d=open(f'{iso}/S{s}/COMPO0{s}.INT','rb').read(); vr=np.zeros((512,1024),np.uint16); p=0; late=[]; PICTURES[s]=pics=[]
    while True:
        t,c,n,_=struct.unpack_from('<iIII',d,p)
        if t not in(1,2,3):
            for x,y,c_ in late: # palettes that only the files of type 3 have (the game loads those pictures itself: stage 5's sky), the first of each place
                if not vr[y,x:x+len(c_)].any(): vr[y,x:x+len(c_)]=c_
            return vr
        q=p+0x2000
        if t==3:
            for i in range(c):
                z,=struct.unpack_from('<I',d,p+16+20*i)
                if z>32 and d[q:q+4]==b'\x10\0\0\0' and struct.unpack_from('<I',d,q+4)[0] in(8,9):
                    m,x,y,w,h=struct.unpack_from('<I4H',d,q+8)
                    if h==1 and 12+w*2==m and x+w<=1024 and y<512:
                        late.append((x,y,np.frombuffer(d,'<u2',w,q+20)))
                        m2,x,y,w,h=struct.unpack_from('<I4H',d,q+8+m)
                        if 12+w*h*2==m2 and x+w<=1024 and y+h<=512: pics.append((x,y,w,h))
                q+=z
        if t==1:
            for i in range(c):
                z,=struct.unpack_from('<I',d,p+16+20*i); fl,=struct.unpack_from('<I',d,q+4); a=q+8
                for _ in range(2 if fl&8 else 1):
                    m,x,y,w,h=struct.unpack_from('<I4H',d,a); vr[y:y+h,x:x+w]=np.frombuffer(d,'<u2',w*h,a+12).reshape(h,w); a+=m
                q+=z
        p+=0x2000+n*2048
def fifteen(a):
    """at most 15 colours and the hole: the commonest, then each texel the nearest"""
    u,n=np.unique(a[a!=0],return_counts=True)
    if len(u)<=15: return a
    P=c555(u).astype(float); C=P[np.argsort(-n)[:15]]
    for _ in range(20):
        k=((P[:,None]-C[None])**2).sum(-1).argmin(1); C=np.array([np.average(P[k==i],axis=0,weights=n[k==i]) if (k==i).any() else C[i] for i in range(15)])
    q=[int(round(c[0]/8.25))|int(round(c[1]/8.25))<<5|int(round(c[2]/8.25))<<10|0x8000 for c in C]; m=dict(zip(u.tolist(),(q[i] for i in k))); return np.vectorize(lambda x:m.get(x,0),otypes=[np.uint16])(a)
GLASS={'1'} # stages whose flat see-through quads are panes before a VDP2 view (conv/view.py): marked, not drawn; what they cover on VDP1 mixed with them
BEHIND={'1':{'TOUROU'}} # models seen only through those panes (stage 1's tower, a picture at z 4150 behind the window at 2450): mixed with the pane that faces as they do
TALL={'7'} # stages where the PS1 leaves out pieces for their size (its GPU draws nothing over 511 lines high): the crowd right before the camera
CART={'3','6','7'} # stages whose changing pictures wait on the cartridge: each such texture has two places in VDP1's memory instead
def dot3(a,b):
    """a·b over the last axis, by numpy's own multiply and sum: the same on every machine (@ and linalg.norm go through BLAS, which
    adds in its own order: Accelerate on macOS and OpenBLAS elsewhere gave different pictures)"""
    return (a*b).sum(-1)
def facing(m,p):
    P=np.array(m['P'],float)[:,:3]; c=[sum(P[v]*w for v,w in x) if isinstance(x,list) else P[x] for x in p['c']]; n=np.cross(c[1]-c[0],c[2]-c[1]); return n/max(np.sqrt(dot3(n,n)),1e-9)
def covered(m,p,c,nv,B,tri,a):
    """the colour that one of the game's triangles shows nearly all over, of the piece's picture a; 0: several, or nothing"""
    P=np.array(m['P'],float)[:,:3]; back=list(B); at=lambda x: P[x] if x<nv else sum(P[v]*w/4096 for v,w in back[x-nv]); q=[at(x) for x in c]; h,w=a.shape
    u=(np.arange(w)+.5)/w; v=((np.arange(h)+.5)/h)[:,None]; X=sum(k[...,None]*z for k,z in(((1-u)*(1-v),q[0]),(u*(1-v),q[1]),(u*v,q[2]),((1-u)*v,q[3])))-P[tri[0]]
    e,f=P[tri[1]]-P[tri[0]],P[tri[2]]-P[tri[0]]; ee,ef,ff=dot3(e,e),dot3(e,f),dot3(f,f); D=ee*ff-ef*ef
    if D<=0: return 0
    xe,xf=dot3(X,e),dot3(X,f); s,t=(ff*xe-ef*xf)/D,(ee*xf-ef*xe)/D; i=a[(s>=0)&(t>=0)&(s+t<=1)]
    if not len(i): return 0
    z,n=np.unique(i,return_counts=True); return int(z[n.argmax()]) if n.max()>=.7*len(i) else 0
def number(x,a): # as stored() numbers them
    u=sorted(set(np.unique(a).tolist())-{0}); return u.index(x)+1 if x in u else 0
def turns(n,pairs):
    """the pieces' numbers in their own order, but that what lies upon others comes after them"""
    under=collections.defaultdict(list); o=[]; state={}
    for a,b in pairs: under[b].append(a)
    def put(i):
        if i in state: return
        state[i]=1
        for a in sorted(under[i]): put(a)
        o.append(i)
    for i in range(n): put(i)
    return o,under
def bands(m,vr):
    """stage 5's second room (V00): seven bands of colour, each triangle sixteen dots of one row of a texture from edge to edge, whose palettes the game turns
    round every picture. As quads: corners, the dots, the palette's row"""
    F=m['faces']; by=collections.defaultdict(list); o=[]
    for k,f in enumerate(F):
        v,uv,_,tp,cl=f; lo=min(u for u,_ in uv); s=[u-lo for u,_ in uv]; assert sorted(set(s))==[0,15]
        one=0 if s.count(0)==1 else 15; i=s.index(one); w=(v[i],v[(i+1)%3],v[(i+2)%3]); by[cl].append((one,w,lo,uv[0][1],tp))
    for cl,L in sorted(by.items(),key=lambda x:x[0]>>6):
        A=[x for x in L if x[0]==0]; B=[x for x in L if x[0]==15]; used=set()
        for _,(a0,b0,b1),lo,row,tp in A: # a0 at the first dot, b0 b1 at the last; its partner has b1 or b0 and the next a
            J=[(j,t) for t in(1,0) for j,(_,(b,p,q),*_r) in enumerate(B) if j not in used and ((b==b1 and q==a0) if t==0 else (b==b0 and p==a0))]; j,t=J[0]; used.add(j); b,p,q=B[j][1]; c=(q,b0,b1,a0) if t else (a0,b0,b1,p)
            x=(tp&15)*64; y=(tp>>4&1)*256+row; dots=[int(vr[y,x+(lo+i)//4])>>4*((lo+i)&3)&15 for i in range(16)]; o.append((c,dots,cl>>6))
        assert len(used)==len(B)
    return o
def block(ver,luts):
    """after the pictures that change: 'PALV', palettes that change; each: the PS1's place x, y, how many versions, where they begin (bytes from here); a version: a hash of
    its sixteen colours as they are loaded, tables, offset of these; a table: its number, sixteen colours"""
    K=sorted(k for k in luts if luts[k]); h=struct.pack('>4sI',b'PALV',len(K)); at=8+12*len(K); vh=b''; body=b''; base=at+12*sum(len(ver[k]) for k in K)
    for k in K:
        h+=struct.pack('>3HxxI',*k,len(ver[k]),at+len(vh))
        for i,c in enumerate(ver[k]):
            z=0
            for x in c: z=(z*31+int(x))&0xFFFFFFFF
            vh+=struct.pack('>III',z,len(luts[k]),base+len(body)); body+=b''.join(struct.pack('>17H',n,*[w[i][j] for j in range(16)]) for n,w in luts[k])
        body+=bytes(-len(body)%4)
    return h+vh+body
def recorded(view,slot,vr,places):
    """what the game's own loads put where no file of type 1 has a picture (stage 5's sky), as the first recorded play has it"""
    from psx import logs
    import glob
    c=view+'/../capture/'; L=logs(sorted(glob.glob(c+'vram_*.bin.gz')+glob.glob(c+'x_vram_*.bin.gz'))).get(int(slot),[])
    if not L: return
    snap=L[0][0]
    for x,y,w,h in places:
        if not vr[y:y+h,x:x+w].any(): vr[y:y+h,x:x+w]=snap[y:y+h,x:x+w]
def versions(view,slot,vr):
    """the palettes the game changes during a song (anger, sickness, the lights), from all recorded plays: {(x, y): [first, the others]}"""
    from psx import logs
    import glob
    if slot=='6': return {} # (it fades all of them in and out: VDP2 does, saturn/src/view.c)
    o={}; c=view+'/../capture/'
    for snap,ch in logs(sorted(glob.glob(c+'vram_*.bin.gz')+glob.glob(c+'x_vram_*.bin.gz'))).get(int(slot),[]):
        for _,x,y,w,h,_,d in ch:
            if y<480 or x>=320 or w%16: continue
            for j in range(h):
                for i in range(0,w,16):
                    k=(x+i,y+j)
                    if slot=='5' and x==96 and 482<=y+j<489 or slot=='4' and x+i==48: continue # (V00's, which turn; the television set's)
                    L=o.setdefault(k,[vr[k[1],k[0]:k[0]+16].astype('<u2').tobytes()]) # (little-endian, as read back below: any machine)
                    for b in(snap[k[1],k[0]:k[0]+16].astype('<u2').tobytes(),d[j,i:i+16].astype('<u2').tobytes()):
                        if b not in L: L.append(b)
    return {k:[np.frombuffer(b,'<u2') for b in L] for k,L in o.items() if len(L)>1}
def study(iso,view,s,slot,vr):
    """all the conversion takes from the study and the captures: the models, their sizes, which pieces turn, the names, what the game's own loads
    put in video RAM (into vr, here), the palettes it changes, the pictures that change (Mouths), and the bending models' names and the box
    of all their poses. tools/saturn/kit/derived.py keeps the same in the recipe, for those who have the disc only"""
    d=f'{view}/s{slot}'; K=pickle.load(open(d+'/tight.pkl','rb')); Z=pickle.load(open(d+'/sizes.pkl','rb'))['size']; recorded(view,slot,vr,PICTURES[s]); M=Mouths(iso,view,s,slot); ver=versions(view,slot,vr)
    J=json.load(open(d+'/scene.json')); pairs=dict(J['versions']['tight']['order']); names_=[m['name'] for m in J['models']]; runs_=[{'8':'dense_bonus.bin.gz','0':'dense_title.bin.gz'}.get(slot,'dense_story.bin.gz')]
    x=f'{view}-x/s{slot}' # the models that only bad or cool play shows
    if os.path.exists(x+'/sizes.pkl'):
        K2=pickle.load(open(x+'/tight.pkl','rb')); Z={**pickle.load(open(x+'/sizes.pkl','rb'))['size'],**Z}; j=json.load(open(x+'/scene.json')); pairs.update({str(int(k)+len(K)):v for k,v in j['versions']['tight']['order'].items()}); names_+=[m['name'] for m in j['models']]; K=K+K2
        runs_+=sorted(f for f in os.listdir(view+'/../capture') if f.startswith('x_dense_') and f[-8]==slot)
    M_,F_={},[]
    import scene # (the study's: not in the kit)
    for r_ in runs_: a_,b_=scene.read(os.path.join(view,'..','capture',r_)); M_.update(a_); F_+=b_
    N_=scene.names(iso,int(slot)); nm_={k:N_.get(scene.face_key(f),'') for k,f in M_.items()}; pose={}
    for f in F_:
        if f['slot']==int(slot):
            for dr in f['draws']:
                V=dr['V']; n_=nm_[dr['model']]; o=pose.get(n_); a=np.array([V.min(0),V.max(0)],float); pose[n_]=a if o is None else np.array([np.minimum(o[0],a[0]),np.maximum(o[1],a[1])])
    return dict(K=K,Z=Z,pairs=pairs,names=names_,M=M,ver=ver,nm=nm_,pose=pose)
def main():
    iso,view,out,s,slot=sys.argv[1:6]; vr=images(iso,s); luts=collections.defaultdict(list)
    if view.endswith('.gz'): # the recipe: the same, from the disc
        sys.path.insert(0,H+'/../kit'); import derived; S_=derived.load(iso,view,s,slot,vr)
    else: S_=study(iso,view,s,slot,vr)
    K,Z,pairs,names_,M,ver,nm_,pose=(S_[k] for k in ('K','Z','pairs','names','M','ver','nm','pose'))
    cuts={(l[1],int(l[2])):int(l[3]) for l in map(str.split,open(H+'/split.txt')) if l[0]==s}
    T={}; tex=[]; texs={}; pals={}; data=b''; far=b''; mo=[]; vt=[]; extra=[]; bends=[]; pc=b''; bl=b''; lost=0; few=0
    upon=0; flagged=0; glass={} # the stage's panes: one colour a facing (the PS1 mixes its glass over whatever is behind, see-through or not)
    if s in GLASS:
        for m in K:
            for p in m['pieces']:
                if p['semi'] and p['g'] is None: glass.setdefault(tuple(np.round(facing(m,p),3)),np.mean([(x&255,x>>8&255,x>>16&255) for x in p['col']],0))
    for mi,m in enumerate(K):
        turn_,under=turns(len(m['pieces']),pairs.get(str(mi),[])); out_={}; lists=[]; zs=Z[m['sum']]
        assert names_[mi]==m['name'] or not under
        if s=='6' and m['name']=='V00': # (its palettes are its own, one after another: saturn/src/render.c, cycle)
            L=bands(m,vr); rows=sorted({r for *_,r in L}); lut={r:pals.setdefault((*[int(x)|0x8000 for x in vr[r,96:112]],'V00',r),len(pals)) for r in rows}; assert [lut[r] for r in rows]==list(range(lut[rows[0]],lut[rows[0]]+7))
            use=sorted({v for c,*_ in L for v in c}); no={v:i for i,v in enumerate(use)}; X=np.array(m['P'],float)[use][:,:3]; mid=(X.min(0)+X.max(0))/2; P=b''
            for c,dots,r in L:
                b=bytes(max(1,a)<<4|max(1,b) for a,b in zip(dots[::2],dots[1::2])); k=((1,16),b,False) # (dot 0 is VDP1's clear one)
                if k not in T: T[k]=len(data)//8; data+=b
                q=(T[k],16//8<<8|1,lut[r],0)
                if q not in texs: texs[q]=len(tex); tex.append(q)
                P+=struct.pack('>8H',*[no[v] for v in c],texs[q],0,0,0)
            vt.append(use); extra.append([int(round(v)) for v in mid]+[int(np.sqrt(((X-mid)**2).sum(1)).max()*1.1+8)]); bends.append(False); mo.append((zlib.crc32(b'V00'),len(L),len(use),len(pc),len(bl))); pc+=P; bl+=struct.pack('>2H',0,0); continue
        P=b''; B={}; n=0; nv=len(m['P']); origin=[]
        panes=[(facing(m,p),np.mean([(x&255,x>>8&255,x>>16&255) for x in p['col']],0)) for p in m['pieces'] if p['semi'] and p['g'] is None] if s in GLASS else []
        for num in turn_:
            p,z=m['pieces'][num],zs[num]; low=[k for a in under[num] for k in out_.get(a,[])]
            if low: lists.append(low); upon+=1
            tag=len(lists) if low else 0
            pane=bool(panes) and p['semi'] and p['g'] is None
            z=z and z[1]; c=[]
            if p['g'] is None and not pane: # plain, but out of a picture whose palette the game changes: one of its dots, as a texture
                f_=m['faces'][p['mem'][0]]
                if len(f_)>4 and f_[1] and ((f_[4]&63)*16,f_[4]>>6) in ver:
                    uv={}
                    for k_ in p['mem']:
                        F_=m['faces'][k_]
                        if len(F_)>4 and F_[1]: uv.update(zip(F_[0],map(tuple,F_[1])))
                    cs=[x[0][0] if isinstance(x,list) and len(x)==1 and abs(x[0][1]-1)<1e-6 else x for x in p['c']] # (a corner of one vertex)
                    if len(cs)==4 and all(isinstance(x,int) and x in uv for x in cs): # through its corners, as the PS1 maps it
                        q_=[np.array(uv[x],float) for x in cs]; t_=((np.arange(32)+.5)/32)[:,None,None]; s_=((np.arange(8)+.5)/8)[None,:,None]
                        L_=q_[0]+(q_[3]-q_[0])*t_; G_=L_+(q_[1]+(q_[2]-q_[1])*t_-L_)*s_; U,V=G_[...,0].astype(int),G_[...,1].astype(int); dot=False
                    else: u_,v_=(int(x) for x in np.mean(f_[1],0)); U,V=np.full((2,8),u_),np.full((2,8),v_); dot=True
                    p=dict(p,g=(U,V),fine=(U,V,None),mask=None,rows=None,tp=f_[3],cl=f_[4],flip=False,col=f_[2],dot=dot); z=(U.shape[1],U.shape[0]) # (W, H): as many as it has
            for x in p['c']:
                if isinstance(x,list):
                    x=[(v,round(w*4096)) for v,w in x if abs(w)>1/8192]
                    if len(x)==1 and abs(x[0][1]-4096)<3: c.append(x[0][0]); continue
                    assert all(-32768<=w<32768 for _,w in x); c.append(nv+B.setdefault(tuple(x),len(B)))
                else: c.append(x)
            if len(c)==3: c.append(c[2])
            t=0xFFFE if pane else 0xFFFF; col=0
            g=np.mean([(x&255,x>>8&255,x>>16&255) for x in p['col']],0)
            if p['g'] is None: col=0x8000|int(g[0])>>3|int(g[1])>>3<<5|int(g[2])>>3<<10
            else:
                U,V,mk=p['fine']
                def raw(vr):
                    a=look(vr,p['tp'],p['cl'],U,V).astype(np.uint16)
                    if mk is not None: a=np.where(mk,a,0).astype(np.uint16)
                    return down(a,*z) if a.any() else down(a,*z)
                kc=((p['cl']&63)*16,p['cl']>>6)
                def others(vr):
                    """the same with the palette's other versions"""
                    o=[]
                    for c_ in ver.get(kc,[])[1:]: v3=vr.copy(); v3[kc[1],kc[0]:kc[0]+16]=c_; o.append(raw(v3))
                    return o
                def drawn(vr):
                    """the piece's picture from this video RAM, at the size it is kept"""
                    nonlocal few,lost
                    a=raw(vr); lost+=not a.any()
                    few+=len(np.unique(a[a!=0]))>15; return np.where(a!=0,fifteen(a)|0x8000,0).astype(np.uint16)
                def stored(a,cart=False,alt=()):
                    """it is stored as numbers of its own colours, whole and once; its tint and the glass before it are the use's: (byte / 8, palette)"""
                    nonlocal data,far
                    u=sorted(set(np.unique(a).tolist())-{0}); ix=np.zeros(a.shape,np.uint8)
                    for i,x in enumerate(u): ix[a==x]=i+1
                    k=(a.shape,ix.tobytes(),cart); b=(ix[:,::2]<<4|ix[:,1::2]).tobytes()
                    if k not in T and cart: T[k]=len(far)//32; far+=b+bytes(-len(b)%32)
                    if k not in T: T[k]=len(data)//8; data+=b+bytes(-len(b)%8)
                    def colours(u):
                        c5=[[x>>5*i&31 for i in range(3)] for x in u]
                        if abs(g-128).max()>2: c5=[[int(min(31,v*g[i]/128)) for i,v in enumerate(q)] for q in c5]
                        if panes or m['name'] in BEHIND.get(s,()):
                            for f,gc in glass.items():
                                if dot3(np.asarray(f,float),facing(m,p))>.99: c5=[[(v+int(gc[i])//8)//2 for i,v in enumerate(q)] for q in c5]; break
                        return tuple([0]+[0x8000|q[0]|q[1]<<5|q[2]<<10 if x else 0 for x,q in zip(u,c5)]+[0x8000]*(15-len(u))) # (0: the PS1's clear colour, in another version; VDP2 shows nothing for 0 too)
                    first=colours(u); w=[first]
                    for b_ in alt: # the commonest colour where each number stands
                        e_=[]
                        for i in range(len(u)): y_,n_=np.unique(b_[ix==i+1],return_counts=True); e_.append(int(y_[n_.argmax()])) # (drawn(): 0 clear, else with 0x8000)
                        w.append(colours(e_))
                    for v_ in w[1:]: # a version with clear colours must clear them all (render.c leaves the piece out; VDP1 clears only dot 0)
                        if 0 in v_[1:len(u)+1] and any(v_[1:len(u)+1]): sys.exit(f'quads: {m["name"]}: a palette version clears some of its colours, not all')
                    if len(set(w))==1: return T[k],pals.setdefault(first,len(pals))
                    key=first+(kc,)+tuple(w[1:]); new=key not in pals; n_=pals.setdefault(key,len(pals))
                    if new: luts[kc].append((n_,w))
                    return T[k],n_
                def entry(size,v,cart=False):
                    nonlocal data
                    """the table's line for what shows those (state, (byte / 8, palette)); one that never changes has one"""
                    if len({x for _,x in v})==1: v=v[:1]
                    q=(*v[0][1][:1],size,v[0][1][1],16*bool(p['flip'])); kq=(q,tuple(ks),tuple(v)) if len(v)>1 else q
                    if kq not in texs:
                        if len(v)>1 and cart: # its two places, the first with what it shows at the start; v's numbers are the cartridge's
                            z_=(size>>8)*4*(size&255); z_+=-z_%8; o=len(data)//8; b=far[q[0]*32:q[0]*32+z_]; data+=b.ljust(z_,b'\0')*2; q=(o,*q[1:])
                        texs[kq]=len(tex); tex.append(q)
                        if len(v)>1: M.tex.append((texs[kq],ks,v,s in CART and not cart))
                    return texs[kq]
                ks=M.touching(p); look0=drawn(vr); st=[((),look0,others(vr))]
                if len(ks)>4: raise SystemExit('a texture over more than four changing places')
                if ks:
                    st=[]
                    for state,patch in M.states(ks):
                        v2=vr.copy()
                        for (x,y,w_,h_),d_ in patch: v2[y:y+h_,x:x+w_]=d_.reshape(h_,w_)
                        st.append((state,drawn(v2),others(v2)))
                h,w=look0.shape; r0,r1=0,h; step=1 if w%16==0 else 2
                if p['rows']: h0=p['g'][0].shape[0]; r0=min(h-1,round(p['rows'][0]*h/h0)); r1=max(r0+1,round(p['rows'][1]*h/h0)); r0-=r0%step
                r=cuts.get((m['name'],num),1) or 1; H_=r1-r0; at=sorted({r0+round(H_*i/r/step)*step for i in range(r)}|{r1}) # (0 is a plain piece's mark, study/split.py: one made a texture here is one piece)
                moving=np.where([any((a[y]!=st[0][1][y]).any() for _,a,_ in st) for y in range(h)])[0]; apart=len(moving) and w*h//2*len(st)>4096 and (moving.max()-moving.min()+1)<.8*h
                if apart: at=sorted(set(at)|{max(r0,min(r1,int(moving.min()))),max(r0,min(r1,int(moving.max())+1))}) # only the rows that change are kept more than once
                T_=[]; many=lambda y0,y1: s in CART and len({a[y0:y1].tobytes() for _,a,_ in st})>2 # (two pictures may as well lie in the two places)
                some=any(many(*y) for y in zip(at,at[1:]))
                for y0,y1 in zip(at,at[1:]):
                    cart=many(y0,y1)
                    if cart: v=[(c_,stored(a[y0:y1],True,[b[y0:y1] for b in B_])) for c_,a,B_ in st]
                    elif apart or some: v=[(c_,stored(a[y0:y1],False,[b[y0:y1] for b in B_])) for c_,a,B_ in st]
                    else: v=[(c_,(o+w*y0//16,pi)) for c_,a,B_ in st for o,pi in [stored(a,False,B_)]]
                    T_.append((y0-r0,y1-r0,entry(w//8<<8|y1-y0,v,cart)))
            if p['g'] is None:
                r=cuts.get((m['name'],num),1) # big ones in rows (study/split.py), so that what is off the screen is left out
                if r==0: assert t==0xFFFF; t=0xFFFD; r=1
                T_=[(i,i+1,t) for i in range(r)]; H_=r
            out_[num]=list(range(n,n+len(T_))) if not pane else []
            if p['g'] is not None and any(x>=nv for x in c): # a corner between vertices is dear: the game's own triangles say first whether it is seen at all
                f_=facing(m,p); Pm=np.array(m['P'],float)[:,:3]; tri=[]; sure=True
                for k in p['mem']:
                    a_,b_,c_=m['faces'][k][0][:3]; nn=np.cross(Pm[b_]-Pm[a_],Pm[c_]-Pm[b_]); l_=np.sqrt(dot3(nn,nn)); sure&=len(m['faces'][k][0])==3 and l_>0 and abs(dot3(nn,f_))/max(l_,1e-9)>.5
                    if l_>0: tri.append((a_,b_,c_) if dot3(nn,f_)>0 else (a_,c_,b_))
                if sure and 0<len(set(tri))<=6: tri=sorted(set(tri)); col=len(origin)+1; shows=[covered(m,p,c,nv,B,t_,st[0][1][r0:r1]) for t_ in tri]; origin+=[[(*t_,number(x_,st[0][1][r0+y0:r0+y1])) for t_,x_ in zip(tri,shows)] for y0,y1,_ in T_]
            one=s in TALL and all(isinstance(x,int) and x<nv for x in c) and {v for k in p['mem'] for v in m['faces'][k][0]}==set(c) # as the PS1 has it, not several in one
            if one: flagged+=1
            sky=m['name'].startswith('SORA') and p['g'] is not None and not p.get('dot',False) # the sky's (stage 5): drawn as far as VDP1 reaches, its corners behind the camera brought along its top and bottom (render.c)
            long=p['g'] is None and len(p['mem'])>2 and t in(0xFFFF,0xFFFD) or p.get('dot',False) # (a dot as a texture: drawn in its colour, cut as well) several of the PS1's triangles in one: cut where the PS1 leaves out the single ones that reach too far
            if len(T_)==1: P+=struct.pack('>8H',*c,T_[0][2],col,tag,65535 if long else 65534 if sky else 511*one); n+=1; continue
            back=list(B); side=lambda x: [(x,4096)] if x<nv else list(back[x-nv])
            def between(a,b,y):
                if y==0: return a
                if y==H_: return b
                q={}
                for k,f in((a,H_-y),(b,y)):
                    for v,w_ in side(k): q[v]=q.get(v,0)+w_*f/H_
                q=[(v,round(x)) for v,x in q.items() if round(x)]; return nv+B.setdefault(tuple(q),len(B))
            for y0,y1,k in T_:
                if p['g'] is not None and col and y0: col+=1
                P+=struct.pack('>8H',between(c[0],c[3],y0),between(c[1],c[2],y0),between(c[1],c[2],y1),between(c[0],c[3],y1),k,col,tag,65535 if long else 65534 if sky else 511*one*(y1-y0)//H_); n+=1
        # only the vertices that are used, numbered anew; blends come after them
        Q=[list(struct.unpack_from('>8H',P,16*i)) for i in range(n)]; use=sorted({x for q in Q for x in q[:4] if x<nv}|{v for b in B for v,_ in b}|{v for o in origin for t_ in o for v in t_[:3]}); no={v:i for i,v in enumerate(use)}; nu=len(use)
        P=b''.join(struct.pack('>8H',*[no[x] if x<nv else x-nv+nu for x in q[:4]],*q[4:]) for q in Q); B={tuple((no[v],w_) for v,w_ in b):i for i,b in enumerate(B)}
        X=np.array(m['P'],float)[use][:,:3]; mid=(X.min(0)+X.max(0))/2; rad=np.sqrt(((X-mid)**2).sum(1)).max()*1.1+8
        un=nm_.get(m['sum']) or m['name'] # its name as conv/arc.py gives it (its file's, by shape and colours: scene.face_key); the study's may be another file's of the same shape
        if not m['rigid'] and un in pose: lo_,hi_=pose[un]; mid=(lo_+hi_)/2; rad=np.sqrt(((hi_-lo_)**2).sum())/2*1.4 # (the box's corner: more than any point)
        ball=[int(round(v)) for v in mid]+[min(65534,int(rad)+1) if m['rigid'] or un in pose else 65535]; vt.append(use); extra.append(ball); bends.append(not m['rigid'])
        mo.append((zlib.crc32(un.encode()),n,nu,len(pc),len(bl))); pc+=P; B=[len(B)]+[y for x in B for y in [len(x)]+[y&0xFFFF for q in x for y in q]]
        at_=[0]
        for l in lists: at_.append(len(B)); B+=[len(l)]+l
        og_=[0]
        for o in origin: og_.append(len(B)); B+=[len(o)]+[x_ for t_ in o for x_ in (no[t_[0]],no[t_[1]],no[t_[2]],t_[3])]
        Q=[list(struct.unpack_from('>8H',P,16*i)) for i in range(n)]; pc=pc[:len(pc)-len(P)]+b''.join(struct.pack('>8H',*q[:5],og_[q[5]] if q[4]<0xFFFD else q[5],at_[q[6]],q[7]) for q in Q); bl+=struct.pack(f'>{len(B)}H',*B)
    at=48; op=at+28*len(mo); ov=op+len(pc); vb=b''; vo=[]
    for u in vt: vo.append(ov+len(vb)); vb+=struct.pack(f'>{len(u)}H',*(8*v for v in u))
    ob=ov+len(vb)
    mb=b''.join(struct.pack('>IHHIII3hH',h,n,v,op+a,ob+b,o_|bd<<31,*e) for (h,n,v,a,b),o_,e,bd in zip(mo,vo,extra,bends)); pc+=vb; ot=ob+len(bl); ot+=-ot%4; tb=b''.join(struct.pack('>4H',*t) for t in tex); ol=ot+len(tb); lb=b''.join(struct.pack('>16H',*l[:16]) for l in pals); od=ol+len(lb); od+=-od%32
    am=M.block(); am+=bytes(-len(am)%4); lm=len(am); am+=block(ver,luts); f=struct.pack('>4sIIIIIIIIIII',b'PAQD',len(mo),len(tex),len(pals),48,ot,ol,od,od+len(data),lm,(od+len(data)+len(am)+2047)//2048*2048 if far else 0,len(far))+mb+pc+bl; f=f.ljust(ot,b'\0')+tb+lb; f=f.ljust(od,b'\0')+data+am
    if far: f=f.ljust(-(-len(f)//2048)*2048,b'\0')+far
    open(f'{out}/S{s}.QD','wb').write(f); print(f'S{s}: {len(mo)} models, {sum(x[1] for x in mo)} quads, {len(tex)} textures {len(data)//1024} KB, {len(pals)} palettes, {upon} upon others, {flagged} with a height, {len(far)//1024} KB for the cartridge, {len(M.tex)} that change ({sum(len(v) for _,_,v,_ in M.tex)} pictures); {few} reduced to 15 colours, {lost} without a picture on the disc')
if __name__=='__main__': main()
