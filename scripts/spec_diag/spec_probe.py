"""spec_probe.py -- checkpoint + dataset provenance probe for specialist_economics.
Read-only. Writes nothing into the repo."""
from __future__ import annotations
import sys, glob, json, hashlib
sys.path.insert(0, "/home/minura/fyp-adair-distill")
import torch, numpy as np
from pathlib import Path
from PIL import Image

REPO = Path("/home/minura/fyp-adair-distill")

CKPTS = {
 "s11_w24_kd":        "runs/s11_w24_kd/*/*/",
 "derain_only_kd":    "runs/derain_only_kd/*/*/",
 "derain_only_kd_s1": "runs/derain_only_kd_s1/*/*/",
 "derain_only":       "runs/derain_only/*/*/",
 "derain_only_s1":    "runs/derain_only_s1/*/*/",
 "derain_w50":        "runs/derain_w50/*/*/",
 "s22_dr1t_w24":      "runs/s22_dr1t_w24/*/*/",
 "s21_dlw":           "runs/s21_dlw/*/*/",
}

print("="*100)
print("CHECKPOINT PROBE")
print("="*100)
for name, pat in CKPTS.items():
    dirs = sorted(glob.glob(str(REPO/pat)))
    if not dirs:
        print(f"{name}: NO RUN DIR"); continue
    d = Path(dirs[-1])
    for which in ("best.pth", "last.pth"):
        p = d/which
        if not p.exists():
            print(f"{name}/{which}: MISSING"); continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"{name}/{which}: LOAD FAILED {e}"); continue
        cfg = ck.get("config", {})
        m = cfg.get("model", {})
        nparam = sum(v.numel() for v in ck["model"].values())
        has_ema = "ema" in ck and ck["ema"] is not None
        # do EMA and raw actually differ?
        ediff = None
        if has_ema:
            ks = [k for k in ck["ema"] if k in ck["model"]]
            if ks:
                num = sum(float((ck["ema"][k].float()-ck["model"][k].float()).abs().sum()) for k in ks)
                den = sum(float(ck["model"][k].float().abs().sum()) for k in ks)
                ediff = num/max(den,1e-12)
        hist = ck.get("history", [])
        best = ck.get("best_psnr")
        print(f"\n--- {name}/{which}")
        print(f"    iteration={ck.get('iteration')}  best_psnr={best}  params={nparam:,}")
        print(f"    arch={m.get('arch')} width={m.get('width')} enc={m.get('enc_blk_nums')} mid={m.get('middle_blk_num')} dec={m.get('dec_blk_nums')}")
        print(f"    tasks={cfg.get('data',{}).get('tasks') or cfg.get('tasks')}  config_source={cfg.get('config_source')}")
        print(f"    val_tasks={cfg.get('eval',{}).get('val_tasks')}")
        print(f"    ema_present={has_ema} rel_L1(ema-raw)={ediff}")
        print(f"    history_len={len(hist)}")
        if hist:
            hk = [k for k in hist[-1] if k.startswith('psnr')]
            print(f"    last hist row: it={hist[-1].get('iteration')} " + " ".join(f"{k}={hist[-1][k]:.4f}" for k in hk))
            # peak
            if any('psnr_derain' in h for h in hist):
                pk = max((h for h in hist if 'psnr_derain' in h), key=lambda h: h['psnr_derain'])
                print(f"    PEAK derain in history: it={pk.get('iteration')} psnr_derain={pk['psnr_derain']:.4f}")

print("\n"+"="*100)
print("DATASET PROVENANCE PROBE")
print("="*100)
base = REPO/"data/test/derain"
sets = ["rain100L","rain100L_a0000","rain100L_a0225","rain100L_a0450","rain100L_a0675","rain100L_a0900"]
def md5(p):
    return hashlib.md5(open(p,'rb').read()).hexdigest()
names = {}
for s in sets:
    ins = sorted((base/s/"input").glob("*.png"))
    tgs = sorted((base/s/"target").glob("*.png"))
    names[s] = [p.name for p in ins]
    print(f"\n{s}: {len(ins)} inputs, {len(tgs)} targets")
    if ins:
        im = np.asarray(Image.open(ins[0]).convert("RGB"))
        tg = np.asarray(Image.open(base/s/"target"/ins[0].name).convert("RGB"))
        print(f"   first={ins[0].name} shape={im.shape} mean|in-tg|={np.abs(im.astype(float)-tg.astype(float)).mean():.3f}")
        print(f"   input md5={md5(ins[0])[:12]}  target md5={md5(base/s/'target'/ins[0].name)[:12]}")

# are the TARGETS identical across sets? (they should be: same clean sources)
print("\n-- target identity across sets (vs rain100L) --")
ref = base/"rain100L"/"target"
for s in sets[1:]:
    common = set(names[s]) & set(names["rain100L"])
    same = 0
    for n in sorted(common)[:20]:
        if md5(ref/n) == md5(base/s/"target"/n): same += 1
    print(f"   {s}: {same}/{min(20,len(common))} of first 20 targets byte-identical to rain100L target; name overlap {len(common)}/{len(names[s])}")

print("\n-- is a0000 input identical to rain100L input? --")
same = sum(1 for n in sorted(set(names['rain100L'])&set(names['rain100L_a0000']))[:20]
           if md5(base/'rain100L'/'input'/n)==md5(base/'rain100L_a0000'/'input'/n))
print(f"   {same}/20 byte-identical  -> {'IDENTICAL' if same==20 else 'DIFFERENT (a0000 is re-synthesised rain, not the native set)'}")

# rain layer statistics: orientation + energy + luminance correlation
print("\n-- rain layer statistics per set (layer = input - target, first 20 images) --")
print(f"   {'set':<18}{'mean|layer|':>12}{'p99 layer':>11}{'dom.angle':>11}{'corr(E,lum)':>13}")
for s in sets:
    mags, p99s, angs, corrs = [], [], [], []
    for n in names[s][:20]:
        a = np.asarray(Image.open(base/s/"input"/n).convert("RGB")).astype(np.float64)
        b = np.asarray(Image.open(base/s/"target"/n).convert("RGB")).astype(np.float64)
        L = (a-b).mean(axis=2)
        mags.append(np.abs(L).mean()); p99s.append(np.percentile(L,99))
        # structure tensor on the rain layer -> dominant streak orientation
        Lp = np.clip(L,0,None)
        gy, gx = np.gradient(Lp)
        Jxx, Jyy, Jxy = (gx*gx).mean(), (gy*gy).mean(), (gx*gy).mean()
        # dominant GRADIENT direction; streak direction is perpendicular
        th = 0.5*np.arctan2(2*Jxy, Jxx-Jyy)
        streak = np.degrees(th)  # gradient orientation
        angs.append(streak)
        # block energy vs block luminance correlation (32x32)
        h,w = Lp.shape
        bs=32
        E,Lu=[],[]
        for i in range(0,h-bs+1,bs):
            for j in range(0,w-bs+1,bs):
                E.append(Lp[i:i+bs,j:j+bs].mean()); Lu.append(b[i:i+bs,j:j+bs].mean())
        if len(E)>3 and np.std(E)>0: corrs.append(np.corrcoef(E,Lu)[0,1])
    print(f"   {s:<18}{np.mean(mags):>12.3f}{np.mean(p99s):>11.2f}{np.mean(angs):>11.2f}{np.mean(corrs) if corrs else float('nan'):>13.3f}")
