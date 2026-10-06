"""Phase B: frozen S48, zero-init 1x1 teacher-feature adapters and rolled controls."""
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from scripts.layer_gap.sanity import S48, dataset, student
from src.data.build import build_multitask_loader, resolve_task_sources
from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint

ORDER = ("enc1", "enc3", "middle", "dec1", "dec2", "dec3",
         "enc0", "enc2", "dec0")
MAP = {"enc0":"encoder_level1", "enc1":"encoder_level2",
       "enc2":"encoder_level3", "enc3":"latent", "middle":"latent",
       "dec0":"decoder_level3", "dec1":"decoder_level2",
       "dec2":"decoder_level1", "dec3":"refinement"}
SITE = {"enc0":"encoders.0", "enc1":"encoders.1", "enc2":"encoders.2",
        "enc3":"encoders.3", "middle":"mid_strip", "dec0":"dec_strip",
        "dec1":"decoders.1", "dec2":"streak_gates.2", "dec3":"streak_gates.3"}


def loader():
    ck=torch.load(S48,map_location="cpu",weights_only=False)
    cfg=ck["config"]["data"]
    del ck
    root=Path(load_paths()["data_root"])
    if not root.is_absolute():
        root=REPO_ROOT/root
    sources=resolve_task_sources(cfg["tasks"],root)
    return build_multitask_loader(sources,batch_size=8,patch_size=128,
        sigmas=tuple(cfg["sigmas"]),num_workers=4,seed=20261006,
        length=1500*8*len(ORDER),cache_budget_gb=.4,
        task_weights=cfg.get("task_weights"))


def capture_teacher(t,x,level):
    got=[]
    h=dict(t.net.named_modules())[level].register_forward_hook(
        lambda _m,_i,o:got.append(o.detach()))
    try:
        with torch.no_grad():
            t(x)
    finally:
        h.remove()
    if len(got)!=1:
        raise RuntimeError("teacher hook failed")
    return got[0]


def aligned(f,size):
    h,w=f.shape[-2:]
    if h==size[0]*2 and w==size[1]*2:
        return F.avg_pool2d(f,2)
    if (h,w)==size:
        return f
    if h>=size[0] and w>=size[1]:
        return F.adaptive_avg_pool2d(f,size)
    return F.interpolate(f,size=size,mode="bilinear",align_corners=False)


def adapter_inject(net,site,feature,adapter):
    module=dict(net.named_modules())[SITE[site]]
    h=module.register_forward_hook(lambda _m,_i,out:out+adapter(aligned(feature,out.shape[-2:])))
    return h


def feature_channels(t,level):
    mod=dict(t.net.named_modules())[level]
    got=[]
    h=mod.register_forward_hook(lambda _m,_i,o:got.append(o.shape[1]))
    try:
        with torch.no_grad():
            t(torch.zeros(1,3,128,128,device="cuda"))
    finally:
        h.remove()
    return got[0]


def site_channels(s,site):
    got=[]
    mod=dict(s.named_modules())[SITE[site]]
    h=mod.register_forward_hook(lambda _m,_i,o:got.append(o.shape[1]))
    try:
        with torch.no_grad():
            s(torch.zeros(1,3,128,128,device="cuda"))
    finally:
        h.remove()
    return got[0]


@torch.no_grad()
def evaluate(s,t,site,matched,control):
    haze=json.loads((REPO_ROOT/"reports/dehaze_brightness/gt_haze.json").read_text())["sots_gt"]
    result={}
    level=MAP[site]
    for task in ("derain","denoise15","denoise25","denoise50","dehaze"):
        if task.startswith("denoise") and task!="denoise25":
            root=Path(load_paths()["data_root"])
            if not root.is_absolute():
                root=REPO_ROOT/root
            ds=build_dataset("denoise",root/"test/denoise/bsd68",
                             sigma=int(task[7:]),seed_mode="filename")
        else:
            ds=dataset(task)
        selected=((name,xc,yc) for name,xc,yc in ds
                  if task!="dehaze" or haze[name.split("_")[0]]<=.15)
        iterator=iter(selected)
        first=next(iterator)
        current=first
        ft=capture_teacher(t,current[1][None].cuda(),level)
        vals={"baseline":[],"matched":[],"control":[]}
        while current is not None:
            name,xc,yc=current
            x=xc[None].cuda()
            following=next(iterator,None)
            donor_item=following if following is not None else first
            donor=capture_teacher(t,donor_item[1][None].cuda(),level)
            for arm in vals:
                if arm=="baseline":
                    pred=s(x)
                else:
                    source=ft if arm=="matched" else donor
                    h=adapter_inject(s,site,source,matched if arm=="matched" else control)
                    try:
                        pred=s(x)
                    finally:
                        h.remove()
                vals[arm].append(psnr(pred[0].float().cpu().permute(1,2,0).numpy(),
                                      yc.permute(1,2,0).numpy(),ADAIR_DEFAULT))
            current=following
            ft=donor
        means={k:sum(v)/len(v) for k,v in vals.items()}
        result[task]={"n":len(vals["baseline"]),"psnr":means,
                      "matched_gain":means["matched"]-means["baseline"],
                      "control_gain":means["control"]-means["baseline"],
                      "control_subtracted_gain":means["matched"]-means["control"]}
    return result


def main():
    for key in ("S48","teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    torch.set_num_threads(8)
    free,_=torch.cuda.mem_get_info()
    if free<8*1024**3:
        raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
    start=time.monotonic(); deadline=start+3*3600
    s=student(S48,"cuda")
    s.requires_grad_(False)
    t=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
    data=iter(loader())
    for site in ORDER:
        output=REPO_ROOT/f"reports/layer_gap/injection_{site}.json"
        if output.exists():
            raise FileExistsError(f"Existing injection output blocks a full-protocol run: {output}")
        if time.monotonic()>=deadline:
            print("3h phase-B deadline reached",flush=True)
            break
        free,_=torch.cuda.mem_get_info()
        if free<8*1024**3:
            print("GPU free below 8 GiB; stopping",flush=True)
            break
        cin=feature_channels(t,MAP[site]);cout=site_channels(s,site)
        adapters=[nn.Conv2d(cin,cout,1).cuda(),nn.Conv2d(cin,cout,1).cuda()]
        for a in adapters:
            nn.init.zeros_(a.weight);nn.init.zeros_(a.bias)
        optimizers=[torch.optim.AdamW(a.parameters(),lr=1e-3) for a in adapters]
        history=[];started=time.monotonic()
        for step in range(1500):
            x,y,_=next(data)
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
            ft=capture_teacher(t,x,MAP[site])
            for arm in range(2):
                optimizers[arm].zero_grad(set_to_none=True)
                feature=ft if arm==0 else ft.roll(1,0)
                h=adapter_inject(s,site,feature,adapters[arm])
                try:
                    out=s(x)
                    loss=torch.sqrt((out-y).square()+1e-6).mean()
                    loss.backward()
                    optimizers[arm].step()
                finally:
                    h.remove()
            if (step+1)%100==0:
                print(site,step+1,"loss",float(loss),"elapsed",round(time.monotonic()-started),flush=True)
                history.append({"step":step+1,"control_loss":float(loss)})
        scores=evaluate(s,t,site,*adapters)
        payload={"site":site,"teacher_level":MAP[site],"student_module":SITE[site],
                 "steps":1500,"batch_size":8,"patch_size":128,"loss":"Charbonnier epsilon=1e-3",
                 "optimizer":"AdamW lr=1e-3","control":"teacher features rolled by one image in each training batch; next-image donor at evaluation, resized to target shape",
                 "train_runtime_s":time.monotonic()-started,"history":history,"evaluation":scores}
        output.write_text(json.dumps(payload,indent=2)+"\n")
        print(site,"saved",flush=True)
        del adapters,optimizers
        gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main()
