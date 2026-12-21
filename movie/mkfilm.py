#!/usr/bin/env python3
"""The PS1's films for the Saturn: Cinepak pictures and the song driver's sound in one file. Build output, never committed.
usage: mkfilm.py DISC.bin OUT_DIR [--check] [NAME ...]     needs ffmpeg (--check, the developer pipeline's only: cc, and saturn/src's decoder run on every film); names as on the Saturn's disc: M0 M0T M1.. (SS/MOVIE*), X1.. Y2.. Z6 (Sn/?MOVIEn)
A file, sectors of 2,048 bytes, big-endian:
  0      'PAFL', width, height, pictures, groups, sectors a group, sectors before the groups, the PS1 file's sectors (150 a second: the game's clock),
         those before its first sound, the ring's sectors (RING), sectors after this one
  then   picture sectors, then the groups: a sound sector (music/xa2mus.py songmono) and picture sectors
  a picture sector: 2,040 bytes, 0xF1 (0xF0: empty, its bytes do not count), its place, 0, what makes the sum of its halfwords 0
The picture sectors' bytes one after another, as they come to lie in a ring of RING * 2,040 bytes: pictures, none across the ring's end (a size of 0: go on
at its beginning). A picture: size, the PS1 sector it is due at (halfword), strips, 1 if it stands alone; a strip: first row, last row + 1, entries of the two
books, kind (0 all blocks, 1 some left as they were, 2 all of the second book), bytes of what follows the books; entries as 2 x 2 dots of RGB555."""
import os,shutil,struct,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../music'); import xa2mus
RING=96; BYTES=2040; GROUP=3752/252 # PS1 sectors a sound sector lasts
NAMES={**{'M'+n:f'SS/MOVIE{n}.STR' for n in('0','0T','1','2','3','5','6','7')},**{f'{k}{s}':f'S{s}/{k}MOVIE{s}.STR' for k,s in('X1','X2','Y2','X3','Y3','X5','Y5','X6','Y6','Z6','X8')}}
class Disc:
    def __init__(s,p): s.p=p
    def raw(s,lba,n=1):
        with open(s.p,'rb') as f: f.seek(lba*2352); return f.read(n*2352)
    def entries(s,lba,size):
        for i in range((size+2047)//2048):
            d,p=s.raw(lba+i)[24:2072],0
            while p<2048 and d[p]: n=d[p+32]; yield d[p+33:p+33+n].decode('latin1').split(';')[0],struct.unpack_from('<I',d,p+2)[0],struct.unpack_from('<I',d,p+10)[0]; p+=d[p]
    def find(s,path):
        r=s.raw(16)[24:2072][156:190]; at=struct.unpack_from('<I',r,2)[0],struct.unpack_from('<I',r,10)[0]
        for part in path.split('/'): at={n:(l,z) for n,l,z in s.entries(*at)}[part]
        return at
def sum0(b):
    b=bytearray(b); b[-2:]=b'\0\0'; b[-2:]=struct.pack('>H',-int(np.frombuffer(bytes(b),'>u2').astype(np.uint64).sum())&0xFFFF); return bytes(b)
BAYER=np.array([0,2,3,1])/4-3/8 # the 2 x 2 dots' share of a step, for the book that is drawn dot for dot
def book(b,fine):
    """entries of four brightnesses and two colours as four words"""
    a=np.frombuffer(b,np.uint8).reshape(-1,6).astype(int); y=a[:,:4]; u=a[:,4].astype(np.uint8).view(np.int8).astype(int)[:,None]; v=a[:,5].astype(np.uint8).view(np.int8).astype(int)[:,None]
    c=[y+2*v,y-np.trunc(u/2).astype(int)-v,y+2*u]; o=0x8000
    for i,x in enumerate(c): o=o|np.clip(np.floor(np.clip(x,0,255)*31/255+.5+(BAYER if fine else 0)),0,31).astype(int)<<5*i
    return o.astype('>u2').tobytes()
def picture(p,due,state):
    """Cinepak's packet in our form"""
    fl=p[0]; w,h,n=struct.unpack_from('>HHH',p,4); at=10; o=b''; y=0; assert n<=6,n
    for s in range(n):
        z,_,_,y1,_=struct.unpack_from('>xxHHHHH',p,at) if False else struct.unpack_from('>HHHHH',p,at+2); end=at+z; hh=struct.unpack_from('>H',p,at+8)[0]; q=at+12; B=[b'',b'']; vec=None
        while q<end:
            k,z2=struct.unpack_from('>HH',p,q); d=p[q+4:q+z2]; q+=z2
            if k in(0x2000,0x2200): B[k==0x2200]=book(d[:len(d)//6*6],k==0x2000)
            elif k in(0x3000,0x3100,0x3200): vec=(k>>8&3,d)
            elif z2>4 or k not in(0x2100,0x2300): raise SystemExit(f'Cinepak chunk {k:x}')
        assert q==end and vec; d=vec[1]; d+=bytes(-len(d)%4)
        o+=struct.pack('>6H',y,y+hh,len(B[0])//8,len(B[1])//8,vec[0],len(d))+B[0]+B[1]+d; y+=hh; at=end
    assert y==h,(y,h); return struct.pack('>IHBB',8+len(o),due,n,not fl&1)+o
def packets(mov):
    t=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pos,size','-of','csv=p=0',mov],text=True); d=open(mov,'rb').read(); o=[]
    for l in t.split():
        z,p=[int(x) for x in l.strip(',').split(',')[:2]]; o.append(d[p:p+z])
    return o
GOP=30; LEVELS=((1,6),(8,6),(20,6),(45,6),(45,3),(150,2)); MOST=13 # sectors a group: 131 a second of the drive's 150
def plan(sizes,due,first,G,C,pre):
    """what each group carries: (ends of the pictures in the stream, bytes of it, picture sectors before the groups and in each), or the PS1 sector at which a picture is late"""
    at=0; end=[]; R=RING*BYTES
    for z in sizes:
        if at%R+z+8>R: at+=-at%R
        at+=z; end.append(at)
    Z=-(-at//BYTES); n=int((G+8)*GROUP)+first+64; shown=np.concatenate([[0],end])[np.searchsorted(due,np.arange(n),'right')].tolist()
    gone=lambda t: shown[max(0,min(n-1,int(t)))] if t>=0 else 0 # bytes shown by then
    done=min(pre,Z); o=[done]
    for g in range(G):
        room=(R-(done*BYTES-gone((g-3)*GROUP+first)))//BYTES-1; m=max(0,min(C-1,Z-done,room)); o.append(m); done+=m
        if done*BYTES<gone((g+1)*GROUP+first): return int((g+1)*GROUP+first) # what is due three sounds from now must be here
    return (end,Z,o) if done==Z else due[-1]
POOL=ThreadPoolExecutor(os.cpu_count()) # (ffmpeg's)
def film(disc,out,name):
    to=f'{out}/{name}.FLM'
    if os.path.exists(to) and os.path.getmtime(to)>max(os.path.getmtime(__file__),os.path.getmtime(H+'/../music/xa2mus.py')): return f'{to} is up to date'
    lba,size=disc.find(NAMES[name]); n=size//2048; raw=disc.raw(lba,n); tmp=f'{out}/tmp-{name}'; os.makedirs(tmp,exist_ok=True)
    last={}; snd=[]; w=h=0
    for i in range(n):
        s=raw[i*2352:i*2352+2352]
        if s[18]&4: snd.append(i); continue
        m,_,k,c,num,z,w_,h_=struct.unpack_from('<HHHHIIHH',s,24)
        if m==0x160: last[num]=i+1; w,h=w_,h_
    due=[last[k] for k in sorted(last)]; assert sorted(last)==list(range(min(last),min(last)+len(last)))
    # the sound: as a song of one channel, whose sectors songmono wants eight apart
    first=snd[0]; step=snd[1]-first; assert all(b-a==step for a,b in zip(snd,snd[1:])) and step==16
    with open(tmp+'/a.bin','wb') as f:
        for i in snd: f.write(raw[i*2352:i*2352+2352]+bytes(7*2352))
    xa2mus.songmono(tmp+'/a.bin',0,8*len(snd),tmp+'/a.mus',[raw[first*2352+17]],jobs=1,say=lambda *_: None)
    A=open(tmp+'/a.mus','rb').read(); A=[A[i:i+2048] for i in range(2048,len(A),2048)]
    open(tmp+'/a.str','wb').write(raw)
    W,Hh=w,h; V=['-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{Hh}','-r','15']
    subprocess.check_call(['ffmpeg','-v','error','-y','-i',tmp+'/a.str','-map','0:v:0','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24',tmp+'/a.rgb'])
    L=[]
    rgb=np.memmap(tmp+'/a.rgb',np.uint8,'r').reshape(-1,Hh,W,3); assert len(rgb)==len(due),(name,len(rgb),len(due))
    def stretch(x): # (one by one: the encoder would begin anew where it likes)
        (q,n),k=x; mov=f'{tmp}/{q}-{n}-{k}.mov'
        subprocess.run(['ffmpeg','-v','error','-y',*V,'-i','-','-c:v','cinepak','-q:v',str(q),'-min_strips',str(min(4,n)),'-max_strips',str(n),'-g','1000',mov],input=rgb[k:k+GOP].tobytes(),check=True)
        P=packets(mov); os.remove(mov); assert len(P)==len(rgb[k:k+GOP]); return [picture(p,d,None) for p,d in zip(P,due[k:])]
    ks=range(0,len(due),GOP)
    for q in LEVELS: # every stretch of GOP pictures stands alone, so each is taken from the best of these that the drive can bring
        L.append(sum(POOL.map(stretch,[(q,k) for k in ks]),[]))
    G=len(A); lv=[0]*-(-len(due)//GOP)
    while True:
        P=[L[lv[i//GOP]][i] for i in range(len(due))]; Z=[len(p) for p in P]; r=plan(Z,due,first,G,MOST,90)
        if isinstance(r,tuple): break
        k=np.searchsorted(due,r)//GOP; c=[(sum(Z[i*GOP:(i+1)*GOP]),i) for i in range(max(0,k-4),min(len(lv),k+1)) if lv[i]<len(LEVELS)-1]
        if not c: raise SystemExit(f'{name}: too much for the drive at {r/150:.0f} s')
        lv[max(c)[1]]+=1
    C,r=next((c,q) for c in range(3,MOST+1) for q in[plan(Z,due,first,G,c,90)] if isinstance(q,tuple)); end,Z,plan_=r
    S=bytearray()
    for p,e in zip(P,end): S+=bytes(e-len(p)-len(S))+p
    S+=bytes(Z*BYTES-len(S))
    o=[]; at=0
    def pics(m,all_):
        nonlocal at
        for j in range(all_):
            full=j<m; b=S[at*BYTES:(at+1)*BYTES] if full else bytes(BYTES); at+=full; o.append(sum0(bytes(b)+struct.pack('>4H',0xF1 if full else 0xF0,len(o)&0xFFFF,0,0)))
    pics(plan_[0],plan_[0])
    for a,m in zip(A,plan_[1:]): o.append(a); pics(m,C-1)
    d=struct.pack('>4s10I',b'PAFL',W,Hh,len(P),G,C,plan_[0],n,first,RING,len(o)).ljust(2048,b'\0')+b''.join(o); open(to+'.new','wb').write(d)
    del rgb # (Windows deletes no file that is still mapped)
    if not os.path.exists(out+'/check_film'):
        os.replace(to+'.new',to); shutil.rmtree(tmp); return f'{to}: {W}x{Hh}, {len(P)} pictures, {G} sounds, {C} sectors a group, {len(d)/1e6:.1f} MB'
    r=subprocess.run([f'{out}/check_film',to+'.new',tmp+'/b.555'],capture_output=True,text=True); e=0; n5=0
    if r.returncode: raise SystemExit(f'{name}: '+r.stdout)
    a=np.memmap(tmp+'/a.rgb',np.uint8,'r').reshape(-1,Hh,W,3); b=np.memmap(tmp+'/b.555','<u2','r').reshape(-1,Hh,W); assert len(a)==len(b); worst=99
    for i in range(0,len(a),5):
        q=np.stack([(b[i]>>5*c&31)*255/31 for c in range(3)],-1); x=((q-a[i])**2).mean(); e+=x; n5+=1; worst=min(worst,10*np.log10(65025/max(x,.01)))
    os.replace(to+'.new',to)
    for f in os.listdir(tmp): os.remove(tmp+'/'+f)
    os.rmdir(tmp); return f'{to}: {W}x{Hh}, {len(P)} pictures, {G} sounds, {C} sectors a group ({C*150/GROUP*2048/1024:.0f} KB/s), {len(d)/1e6:.1f} MB, {10*np.log10(65025/(e/n5)):.1f} dB (stretches by quality: {[lv.count(i) for i in range(len(LEVELS))]}), worst {worst:.1f}; '+r.stdout.split(': ')[-1].strip()
def attempt(*a):
    try: return film(*a)
    except SystemExit as x: return 'FAILED: '+str(x)
def main():
    arg=sys.argv[3:]; check='--check' in arg; arg=[x for x in arg if x!='--check']
    disc,out,names=Disc(sys.argv[1]),sys.argv[2],arg or list(NAMES); os.makedirs(out,exist_ok=True)
    if os.path.exists(out+'/check_film'): os.remove(out+'/check_film') # (film() checks with it when it is there: never an old one)
    if check: subprocess.check_call(['cc','-O2','-I'+H+'/../../../saturn/src','-o',out+'/check_film',H+'/check_film.c',H+'/../../../saturn/src/film_pic.c']) # only when asked (pipeline.py): the user kit needs no C
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(lambda n: attempt(disc,out,n),sorted(names,key=lambda n:-disc.find(NAMES[n])[1])): print(r,flush=True)
main()
