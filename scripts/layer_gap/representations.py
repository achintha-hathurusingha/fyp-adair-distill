"""A2-A4: matched-crop stage CKA, linear readouts, energy and GAP probes."""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.layer_gap.gap_budget import MODELS
from scripts.layer_gap.sanity import dataset, student
from src.data.datasets import build_dataset
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint

STAGES = ["intro", "enc0", "enc1", "enc2", "enc3", "middle",
          "dec0", "dec1", "dec2", "dec3", "pre_ending"]
LEVELS = ["encoder_level1", "encoder_level2", "encoder_level3", "latent",
          "decoder_level3", "decoder_level2", "decoder_level1", "refinement",
          "fre1", "fre2", "fre3"]


def student_hooks(net):
    names = ["intro"]
    for i in range(4):
        names.append(f"encoders.{i}")
    names.append("mid_strip" if net.mid_strip is not None else "middle_blks")
    for i in range(4):
        if net.streak_gates is not None and str(i) in net.streak_gates:
            names.append(f"streak_gates.{i}")
        elif i == 0 and net.dec_strip is not None:
            names.append("dec_strip")
        else:
            names.append(f"decoders.{i}")
    names.append("ending")
    return names


def capture(net, x, names, pre_last=False):
    modules = dict(net.named_modules())
    got = {}
    handles = []
    for i, name in enumerate(names):
        if pre_last and i == len(names)-1:
            handles.append(modules[name].register_forward_pre_hook(
                lambda _m, inp, k=i: got.__setitem__(k, inp[0].detach())))
        else:
            handles.append(modules[name].register_forward_hook(
                lambda _m, _inp, out, k=i: got.__setitem__(k, out.detach())))
    try:
        with torch.no_grad():
            net(x)
    finally:
        for h in handles:
            h.remove()
    if len(got) != len(names):
        raise RuntimeError(f"missing hooks {set(range(len(names)))-set(got)}")
    return [got[i] for i in range(len(names))]


def crop256(x):
    h, w = x.shape[-2:]
    a, b = (h-256)//2, (w-256)//2
    if h < 256 or w < 256:
        return F.pad(x, (0, max(0,256-w), 0, max(0,256-h)), mode="reflect")
    return x[..., a:a+256, b:b+256]


def examples(task, n=40):
    haze = json.loads((REPO_ROOT / "reports/dehaze_brightness/gt_haze.json").read_text())["sots_gt"]
    if task.startswith("denoise") and task != "denoise25":
        root = Path(load_paths()["data_root"])
        if not root.is_absolute():
            root = REPO_ROOT / root
        ds = build_dataset("denoise", root / "test/denoise/bsd68", sigma=int(task[7:]), seed_mode="filename")
    else:
        ds = dataset(task)
    count = 0
    for name, x, y in ds:
        if task == "dehaze" and haze[name.split("_")[0]] > .15:
            continue
        yield name, crop256(x[None]), crop256(y[None])
        count += 1
        if count == n:
            break


def rows(f):
    return F.adaptive_avg_pool2d(f.float(), (8, 8))[0].flatten(1).T.cpu().numpy()


def spectral(f):
    f = f.float()
    h, w = f.shape[-2:]
    p = torch.fft.rfft2(f, norm="ortho").abs().square().sum((0, 1))
    fy = torch.fft.fftfreq(h, device=f.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=f.device)[None, :]
    r = (fy.square()+fx.square()).sqrt()*2
    weight = torch.ones(w//2+1, device=f.device)
    weight[1:-1 if w % 2 == 0 else None] = 2
    return np.array([float((p*weight[None,:]*m).sum()) for m in
                     (r < .125, (r >= .125)&(r < .5), r >= .5)])


def rank(x):
    x = x - x.mean(0)
    c = (x.T@x)/max(1,len(x)-1)
    return float(np.trace(c)**2 / max(np.square(c).sum(), 1e-30))


def cka(x,y):
    x = x-x.mean(0); y=y-y.mean(0)
    xy=x.T@y; xx=x.T@x; yy=y.T@y
    return float(np.square(xy).sum()/np.sqrt(np.square(xx).sum()*np.square(yy).sum()))


def readout(train, test, target, clip=False):
    ntrain = 20*64
    reg = Ridge(alpha=1e-3*float(np.var(train[:ntrain],axis=0).mean())*ntrain)
    reg.fit(train[:ntrain], target[:ntrain])
    pred = reg.predict(test[ntrain:])
    if clip:
        pred = np.clip(pred, 0, 1)
    truth = target[ntrain:]
    err = ((pred-truth)**2).reshape(20,64,3).mean(axis=(1,2))
    return float(np.mean(-10*np.log10(np.maximum(err,1e-12))))


def probe(gaps, labels):
    out = {}
    labels = np.asarray(labels)
    for key in ("task", "sigma", "rain_fraction", "airlight", "beta"):
        yy = np.array([v.get(key,np.nan) for v in labels], dtype=object)
        mask = np.array([v is not None and v==v for v in yy])
        if mask.sum() < 20:
            continue
        y = yy[mask]
        data = np.asarray(gaps)[mask]
        if key in ("task", "sigma"):
            y = y.astype(str)
            if len(set(y)) < 2:
                continue
            cv = StratifiedKFold(5,shuffle=True,random_state=20261006)
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            pred = cross_val_predict(model,data,y,cv=cv)
            out[key] = {"n":len(y),"accuracy":float(np.mean(pred==y)),
                        "chance":float(max(np.unique(y,return_counts=True)[1])/len(y))}
        else:
            y=y.astype(float)
            cv=KFold(5,shuffle=True,random_state=20261006)
            model=make_pipeline(StandardScaler(),Ridge(alpha=10))
            pred=cross_val_predict(model,data,y,cv=cv)
            out[key]={"n":len(y),"r2":float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)),
                      "mae":float(np.mean(np.abs(pred-y)))}
    return out


def main():
    for key in ("S48", "teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    torch.set_num_threads(8)
    for label,path in MODELS.items():
        if label=="teacher":
            continue
        output=REPO_ROOT/f"reports/layer_gap/representations_{label}.json"
        if output.exists():
            continue
        free,_=torch.cuda.mem_get_info()
        if free < 8*1024**3:
            raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
        s=student(path,"cuda")
        t=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
        sn=student_hooks(s)
        result={"model":label,"student_hook_modules":dict(zip(STAGES,sn)),
                "teacher_hook_modules":LEVELS,"task":{},"probes":{},
                "protocol":"First 40 sorted images (clear-GT SOTS filtered), centre 256 crops. Teacher features resized to student resolution then both pooled to 8x8 for linear CKA and 20/20-image ridge readouts. Same pixel rows across stages; target pooled to 8x8. Energy/rank/spectra measured on native cropped feature maps."}
        gaps={k:[] for k in STAGES+LEVELS}
        labels=[]
        start=time.monotonic()
        for task in ("derain","denoise15","denoise25","denoise50","dehaze"):
            ss=[[] for _ in STAGES]; tt=[[] for _ in LEVELS]
            sy=[[] for _ in STAGES]; sd=[[] for _ in STAGES]
            ty=[[] for _ in LEVELS]; td=[[] for _ in LEVELS]
            se=np.zeros((len(STAGES),3)); te=np.zeros((len(LEVELS),3))
            senergy=np.zeros(len(STAGES)); tenergy=np.zeros(len(LEVELS))
            srank=[[] for _ in STAGES]; trank=[[] for _ in LEVELS]
            count=0
            for name,x,y in examples(task):
                x=x.cuda(); y=y.cuda()
                sf=capture(s,x,sn,True)
                tf=capture(t.net,x,LEVELS)
                base={"task":"denoise" if task.startswith("denoise") else task,
                      "sigma":int(task[7:]) if task.startswith("denoise") else None,
                      "rain_fraction":None,"airlight":None,"beta":None}
                if task=="derain":
                    base["rain_fraction"]=float(F.max_pool2d(((x-y).abs().amax(1,keepdim=True)>8/255).float(),3,1,1).mean())
                if task=="dehaze":
                    parts=name.split("_")
                    base["airlight"],base["beta"]=float(parts[1]),float(parts[2])
                labels.append(base)
                for j,f in enumerate(sf):
                    aligned=F.adaptive_avg_pool2d(y,f.shape[-2:])
                    deg=F.adaptive_avg_pool2d(x-y,f.shape[-2:])
                    ss[j].append(rows(f)); sy[j].append(rows(aligned)); sd[j].append(rows(deg))
                    gaps[STAGES[j]].append(f.float().mean((-1,-2))[0].cpu().numpy())
                    senergy[j]+=float(f.float().square().mean())
                    se[j]+=spectral(f)
                    srank[j].append(rank(rows(f)))
                for j,f in enumerate(tf):
                    aligned=F.adaptive_avg_pool2d(y,f.shape[-2:])
                    deg=F.adaptive_avg_pool2d(x-y,f.shape[-2:])
                    tt[j].append(rows(f)); ty[j].append(rows(aligned)); td[j].append(rows(deg))
                    gaps[LEVELS[j]].append(f.float().mean((-1,-2))[0].cpu().numpy())
                    tenergy[j]+=float(f.float().square().mean())
                    te[j]+=spectral(f)
                    trank[j].append(rank(rows(f)))
                count+=1
            if count!=40:
                raise RuntimeError(f"{task}: only {count} examples")
            ss=[np.concatenate(v).astype(np.float64) for v in ss]
            tt=[np.concatenate(v).astype(np.float64) for v in tt]
            matrix=[]
            for i in range(len(STAGES)):
                matrix.append([cka(ss[i],tt[j]) for j in range(len(LEVELS))])
            result["task"][task]={"n":count,"cka":matrix,
                "student":{STAGES[j]:{"clean_readout_psnr":readout(ss[j],ss[j],np.concatenate(sy[j]),True),
                    "layer_readout_psnr":readout(ss[j],ss[j],np.concatenate(sd[j])),
                    "mean_activation_energy":senergy[j]/count,"effective_rank":float(np.mean(srank[j])),
                    "spectral_fraction":(se[j]/se[j].sum()).tolist()} for j in range(len(STAGES))},
                "teacher":{LEVELS[j]:{"clean_readout_psnr":readout(tt[j],tt[j],np.concatenate(ty[j]),True),
                    "layer_readout_psnr":readout(tt[j],tt[j],np.concatenate(td[j])),
                    "mean_activation_energy":tenergy[j]/count,"effective_rank":float(np.mean(trank[j])),
                    "spectral_fraction":(te[j]/te[j].sum()).tolist()} for j in range(len(LEVELS))}}
            print(label,task,"done",flush=True)
        for key in gaps:
            result["probes"][key]=probe(gaps[key],labels)
        result["runtime_s"]=time.monotonic()-start
        output.write_text(json.dumps(result,indent=2)+"\n")
        print(label,"saved",result["runtime_s"],flush=True)
        del s,t
        gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main()
