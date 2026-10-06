"""A5 frozen-teacher single-module inference ablations on audit sets."""
import json
import time

import torch

from scripts.layer_gap.sanity import dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, teacher_checkpoint


def main():
    for key in ("S48","teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    free,_=torch.cuda.mem_get_info()
    if free<8*1024**3:
        raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
    torch.set_num_threads(8)
    teacher=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
    haze=json.loads((REPO_ROOT/"reports/dehaze_brightness/gt_haze.json").read_text())["sots_gt"]
    base=json.loads((REPO_ROOT/"reports/layer_gap/gap_budget_teacher.json").read_text())["tasks"]
    result={"source":"frozen released AdaIR all_in_one checkpoint",
            "prior":"reports/dehaze_dataset_comparison.md: released masks are empty, but other FreModule attention operations may still matter",
            "baseline":{k:base[k]["mean_psnr"] for k in ("derain","denoise25","dehaze")},
            "ablations":{}}
    start=time.monotonic()
    for key in ("fre1","fre2","fre3","fre1.frequency_refine","fre2.frequency_refine","fre3.frequency_refine"):
        module=dict(teacher.net.named_modules())[key]
        if key.endswith("frequency_refine"):
            h=module.register_forward_hook(lambda _m,inputs,_out:inputs[0]+inputs[1])
            bypass="low + high (remove learned spatial/channel gates and projection)"
        else:
            h=module.register_forward_hook(lambda _m,inputs,_out:inputs[1])
            bypass="identity on decoder feature y"
        out={}
        try:
            with torch.no_grad():
                for task in ("derain","denoise25","dehaze"):
                    values=[]
                    for name,xc,yc in dataset(task):
                        if task=="dehaze" and haze[name.split("_")[0]]>.15:
                            continue
                        pred=teacher(xc[None].cuda())[0].float().cpu().permute(1,2,0).numpy()
                        values.append(psnr(pred,yc.permute(1,2,0).numpy(),ADAIR_DEFAULT))
                    val=sum(values)/len(values)
                    out[task]={"n":len(values),"psnr":val,"dpsnr":val-result["baseline"][task]}
                    print(key,task,len(values),val,"d",out[task]["dpsnr"],flush=True)
        finally:
            h.remove()
        result["ablations"][key]={"bypass":bypass,"tasks":out}
    result["runtime_s"]=time.monotonic()-start
    path=REPO_ROOT/"reports/layer_gap/frequency_ablation.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
