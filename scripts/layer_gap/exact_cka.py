"""Pairwise spatially aligned full student-stage × teacher-level linear CKA."""
import gc
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts.layer_gap.gap_budget import MODELS
from scripts.layer_gap.representations import LEVELS, STAGES, capture, cka, examples, rows, student_hooks
from scripts.layer_gap.sanity import student
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, teacher_checkpoint


def align(f,size):
    h,w=f.shape[-2:]
    if (h,w)==size:
        return f
    if h>=size[0] and w>=size[1]:
        return F.adaptive_avg_pool2d(f.float(),size)
    return F.interpolate(f.float(),size=size,mode="bilinear",align_corners=False)


def main():
    for key in ("S48","teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    torch.set_num_threads(8)
    for label,path in MODELS.items():
        if label=="teacher":
            continue
        out=REPO_ROOT/f"reports/layer_gap/cka_exact_{label}.json"
        if out.exists():
            continue
        free,_=torch.cuda.mem_get_info()
        if free<8*1024**3:
            raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
        s=student(path,"cuda")
        t=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
        sn=student_hooks(s)
        result={"model":label,"protocol":"40 centred 256×256 crops/task. For each student-stage × teacher-level pair, teacher feature is adaptively average-pooled or bilinearly enlarged to the student native resolution. Both are then average-pooled to a common 8×8 grid for 64 matched spatial rows/image. Full linear CKA across all 2,560 rows.","tasks":{}}
        start=time.monotonic()
        for task in ("derain","denoise15","denoise25","denoise50","dehaze"):
            sx=[[] for _ in STAGES]
            tx=[[[] for _ in LEVELS] for _ in STAGES]
            for name,x,y in examples(task):
                x=x.cuda()
                sf=capture(s,x,sn,True)
                tf=capture(t.net,x,LEVELS)
                for i,f in enumerate(sf):
                    sx[i].append(rows(f))
                    for j,g in enumerate(tf):
                        tx[i][j].append(rows(align(g,f.shape[-2:])))
            xx=[np.concatenate(v).astype(np.float64) for v in sx]
            matrix=[[cka(xx[i],np.concatenate(tx[i][j]).astype(np.float64))
                     for j in range(len(LEVELS))] for i in range(len(STAGES))]
            result["tasks"][task]={"student_stages":STAGES,"teacher_levels":LEVELS,"cka":matrix}
            print(label,task,"exact CKA done",flush=True)
        result["runtime_s"]=time.monotonic()-start
        out.write_text(json.dumps(result,indent=2)+"\n")
        del s,t
        gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main()
