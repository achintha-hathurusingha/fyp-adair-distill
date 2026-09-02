"""Authoritative check of the +1.864 dilution headline.
Re-score b0v3 SEED 0 best.pth (it=69000) on CLEAN rain100L derain.
The claim: this equals 35.238, giving 37.102 - 35.238 = +1.864 vs derain_only@23k.
"""
import sys, glob, os
import numpy as np, torch
from PIL import Image
sys.path.insert(0, ".")
from src.models.student_v3 import build_student_v3
import yaml

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IN_D, GT_D = "data/test/derain/rain100L/input", "data/test/derain/rain100L/target"

def psnr(a,b):
    m=np.mean((a-b)**2); return 100.0 if m<=0 else 10.0*np.log10(255.0**2/m)
def run(m,arr,mult=8):
    x=torch.from_numpy(arr.astype(np.float32)/255.).permute(2,0,1)[None].to(DEV)
    h,w=x.shape[-2:]; x=torch.nn.functional.pad(x,(0,(-w)%mult,0,(-h)%mult),mode="reflect")
    with torch.no_grad(): y=m(x)
    return np.clip(y[...,:h,:w].clamp(0,1)[0].permute(1,2,0).cpu().numpy()*255.,0,255)

# find b0v3 SEED 0 (best.pth at 69k)
cands = sorted(glob.glob("runs/b0v3/*/*seed0*/best.pth"))
if not cands:
    cands = [p for p in glob.glob("runs/b0v3/*/*/best.pth")
             if "seed0" in p or torch.load(p,map_location="cpu",weights_only=False).get("iteration")==69000]
ck = cands[0]
d = torch.load(ck, map_location=DEV, weights_only=False)
print(f"checkpoint: {'/'.join(ck.split('/')[-2:])}   iteration={d.get('iteration')}   seed dir={ck.split('/')[-2]}")
cfg = yaml.safe_load(open("configs/train/b0v3.yaml"))
m = build_student_v3(cfg["arch"]).to(DEV).eval()
sd = d.get("model", d); m.load_state_dict({k.replace("module.",""):v for k,v in sd.items() if hasattr(v,"shape")}, strict=False)

tot=n=0
for fn in sorted(os.listdir(IN_D)):
    g=os.path.join(GT_D,fn)
    if not os.path.exists(g): continue
    x=np.asarray(Image.open(os.path.join(IN_D,fn)).convert("RGB"),np.float64)
    y=np.asarray(Image.open(g).convert("RGB"),np.float64)
    if x.shape!=y.shape: continue
    tot+=psnr(run(m,x),y); n+=1
clean=tot/n
print(f"\nb0v3 SEED0 @69k CLEAN rain100L derain (n={n}): {clean:.4f}")
print(f"  claimed value                                  : 35.238")
print(f"  derain_only @23k CLEAN (interp)                : 37.1018")
print(f"  epoch-matched dilution = 37.1018 - {clean:.3f}     : {37.1018-clean:+.4f}")
print(f"  claimed +1.864 -> {'CONFIRMED' if abs((37.1018-clean)-1.864)<0.15 else 'DISCREPANCY'}")
