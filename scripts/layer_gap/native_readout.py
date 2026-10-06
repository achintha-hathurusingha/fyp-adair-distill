"""Native-resolution ridge readouts, adapting diag_decoder.Moments to all stages."""
import gc
import json
import math
import time

import torch
import torch.nn.functional as F

from reports.decoder_block.diag_decoder import Moments
from scripts.layer_gap.gap_budget import MODELS
from scripts.layer_gap.representations import LEVELS, STAGES, capture, examples, student_hooks
from scripts.layer_gap.sanity import student
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, teacher_checkpoint


def points(f, target, seed):
    _,c,h,w=f.shape
    rng=torch.Generator(device="cpu").manual_seed(seed)
    idx=torch.randint(h*w,(512,),generator=rng,device="cpu").to(f.device)
    x=f[0].flatten(1)[:,idx].T.float().cpu()
    y=target[0].flatten(1)[:,idx].T.float().cpu()
    return x,y


def fit_add(moments, features, clean, layer, image_index, model_index):
    for j,f in enumerate(features):
        yy=F.adaptive_avg_pool2d(clean,f.shape[-2:])
        dd=F.adaptive_avg_pool2d(layer,f.shape[-2:])
        for key,target in (("clean",yy),("layer",dd)):
            x,y=points(f,target,20261006+image_index*1000+j*10+model_index)
            if key not in moments[j]:
                moments[j][key]=Moments(x.shape[1],3)
            moments[j][key].add(x,y)


def test_add(scores, fits, constants, features, clean, layer):
    for j,f in enumerate(features):
        yy=F.adaptive_avg_pool2d(clean,f.shape[-2:])
        dd=F.adaptive_avg_pool2d(layer,f.shape[-2:])
        for key,target in (("clean",yy),("layer",dd)):
            coef,bias,_=fits[j][key]
            pred=F.conv2d(f.float(),coef.T[:, :, None, None].to(f.device),bias.to(f.device))
            if key=="clean":
                pred=pred.clamp(0,1)
            mse=(pred-target).square().mean()
            scores[j][key].append(float(-10*torch.log10(mse.clamp_min(1e-12))))
            const=constants[j][key].to(f.device).view(1,3,1,1)
            cmse=(const-target).square().mean()
            scores[j][key+"_constant"].append(float(-10*torch.log10(cmse.clamp_min(1e-12))))


def main():
    for key in ("S48","teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    torch.set_num_threads(8)
    for label,path in MODELS.items():
        if label=="teacher":
            continue
        out=REPO_ROOT/f"reports/layer_gap/native_readout_{label}.json"
        if out.exists():
            continue
        free,_=torch.cuda.mem_get_info()
        if free<8*1024**3:
            raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
        s=student(path,"cuda")
        t=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
        sn=student_hooks(s)
        result={"model":label,"protocol":"First 40 sorted 256x256 centre crops/task, fit 20 images using 512 sampled native-resolution spatial rows/image/stage, test last 20 images on all native stage pixels; target average-pooled to stage resolution. Ridge lambda from diag_decoder.Moments.ridge (0.001 × mean centred feature variance). Clean predictions clipped to [0,1]; degradation-layer predictions unbounded.","tasks":{}}
        start=time.monotonic()
        for task in ("derain","denoise15","denoise25","denoise50","dehaze"):
            moments={"student":[{} for _ in STAGES],"teacher":[{} for _ in LEVELS]}
            scores={"student":[{"clean":[],"layer":[],"clean_constant":[],"layer_constant":[]} for _ in STAGES],
                    "teacher":[{"clean":[],"layer":[],"clean_constant":[],"layer_constant":[]} for _ in LEVELS]}
            fits=None;constants=None
            for image_index,(_name,x,y) in enumerate(examples(task)):
                x=x.cuda();y=y.cuda()
                sf=capture(s,x,sn,True)
                tf=capture(t.net,x,LEVELS)
                if image_index<20:
                    fit_add(moments["student"],sf,y,x-y,image_index,0)
                    fit_add(moments["teacher"],tf,y,x-y,image_index,1)
                    if image_index==19:
                        fits={kind:[{k:v.ridge() for k,v in stage.items()} for stage in moments[kind]]
                              for kind in ("student","teacher")}
                        constants={kind:[{k:(v.sy/v.n).float() for k,v in stage.items()} for stage in moments[kind]]
                                   for kind in ("student","teacher")}
                else:
                    test_add(scores["student"],fits["student"],constants["student"],sf,y,x-y)
                    test_add(scores["teacher"],fits["teacher"],constants["teacher"],tf,y,x-y)
            result["tasks"][task]={kind:{name:{k:sum(scores[kind][j][k])/20 for k in ("clean","layer","clean_constant","layer_constant")}
                                          for j,name in enumerate(STAGES if kind=="student" else LEVELS)}
                                   for kind in ("student","teacher")}
            print(label,task,"native readout done",flush=True)
        result["runtime_s"]=time.monotonic()-start
        out.write_text(json.dumps(result,indent=2)+"\n")
        del s,t
        gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main()
