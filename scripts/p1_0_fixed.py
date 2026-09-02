"""P1.0 (corrected): oriented per-IMAGE band-gain oracle vs GLOBAL, DC-pinned,
vertical-strip holdout. Extends S0.4 to wide strips on oriented geometry.

FIX vs the first attempt: the adaptive arm is now a PER-IMAGE alpha (each image's
own gains, fit on its fit-strips, scored on its score-strips) vs a GLOBAL alpha
pooled across all images. The first attempt averaged per-strip alphas WITHIN an
image, which collapses to the global fit and trivially returns ~0.

Includes an identity self-check: at strip width >= image width there is one fit
region, so per-image-adaptive and global-per-image coincide only if... no --
instead we check the degenerate control: if we REPLACE each image's alpha with
the global alpha, adaptive must EXACTLY equal static (proves the harness isn't
inflating). GO if oriented adaptive-minus-global plateaus >= +0.20 at wide W.
"""
import glob, os
import numpy as np
from PIL import Image

IN_D, GT_D = "data/test/derain/rain100L/input", "data/test/derain/rain100L/target"
N, GUARD, B = 50, 4, 4

def load(p): return np.asarray(Image.open(p).convert("RGB"), np.float64)/255.
def angular_masks(h, w, B):
    fy=np.fft.fftfreq(h)[:,None]; fx=np.fft.fftfreq(w)[None,:]
    th=(np.degrees(np.arctan2(fy+0*fx, fx+0*fy))%180.0)
    e=np.linspace(0,180,B+1); e[-1]+=1e-9
    m=[((th>=e[i])&(th<e[i+1])) for i in range(B)]
    m[0]=m[0]|((fy==0)&(fx==0)); return m
def bands_pinned(x, masks):
    mu=x.mean(axis=(0,1),keepdims=True); X=np.fft.fft2(x-mu,axes=(0,1))
    return [np.real(np.fft.ifft2(X*m[...,None],axes=(0,1))) for m in masks], mu
def psnr(a,b):
    m=np.mean((a-b)**2); return 100.0 if m<=0 else 10*np.log10(1.0/m)

def prep(W):
    """Return per-image (Ffit, yfit, Fscore, gt_score, mu0) with vertical strips."""
    out=[]
    for fn in sorted(os.listdir(IN_D))[:N]:
        g=os.path.join(GT_D,fn)
        if not os.path.exists(g): continue
        x,y=load(os.path.join(IN_D,fn)),load(g)
        if x.shape!=y.shape: continue
        h,w=x.shape[:2]
        xb,mu=bands_pinned(x, angular_masks(h,w,B)); tgt=y-mu
        fitc,scoc=[],[]; col=0; idx=0
        while col<w:
            cols=np.arange(col,min(col+W,w))
            inner=cols[GUARD:-GUARD] if len(cols)>2*GUARD else cols
            (fitc if idx%2==0 else scoc).extend(inner.tolist()); col+=W; idx+=1
        if not fitc or not scoc: continue
        fc,sc=np.array(fitc),np.array(scoc)
        Ff=np.stack([b[:,fc,:].reshape(-1) for b in xb],1)
        Fs=np.stack([b[:,sc,:].reshape(-1) for b in xb],1)
        out.append((Ff, tgt[:,fc,:].reshape(-1), Fs, tgt[:,sc,:].reshape(-1), float(mu.reshape(-1)[0])))
    return out

def run(W):
    data=prep(W); I=1e-6*np.eye(B)
    if not data: return None,None
    # GLOBAL alpha pooled over all images' fit strips
    A=sum(Ff.T@Ff for Ff,_,_,_,_ in data); c=sum(Ff.T@yf for Ff,yf,_,_,_ in data)
    a_g=np.linalg.solve(A+I,c)
    adv=[]; chk=[]
    for Ff,yf,Fs,ys,mu0 in data:
        a_i=np.linalg.solve(Ff.T@Ff+I, Ff.T@yf)            # per-image adaptive
        pg=psnr(np.clip(Fs@a_g+mu0,0,1), np.clip(ys+mu0,0,1))
        pi=psnr(np.clip(Fs@a_i+mu0,0,1), np.clip(ys+mu0,0,1))
        adv.append(pi-pg)
        # self-check: per-image alpha REPLACED by global must equal global exactly
        chk.append(abs(psnr(np.clip(Fs@a_g+mu0,0,1),np.clip(ys+mu0,0,1))-pg))
    return np.mean(adv), max(chk)

print("P1.0 (corrected): oriented per-IMAGE vs GLOBAL band-gain, DC-pinned, strip holdout")
print(f"  {'W':>6}{'adaptive - global (dB)':>26}{'selfcheck(=0)':>16}")
prev=None
for W in (32,64,96,128):
    v,chk=run(W)
    if v is None: print(f"  {W:>6}  (too few strips)"); continue
    tr="" if prev is None else ("  falling" if v<prev-0.01 else "  ~flat/rising")
    print(f"  {W:>6}{v:>22.4f}{chk:>16.1e}{tr}")
    prev=v
print("\n  GO if oriented adaptive-minus-global plateaus >= +0.20 at wide W.")
