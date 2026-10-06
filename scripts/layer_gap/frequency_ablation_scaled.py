"""Scale-preserving FreModule residual ablation, complementing identity bypass."""
import json
import time
from pathlib import Path

import torch

from scripts.layer_gap.sanity import dataset
from src.data.datasets import build_dataset
from src.eval.metrics import ADAIR_DEFAULT, psnr
from src.models.teacher_wrapper import load_teacher
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint


def get_dataset(task):
    if task in ("derain","denoise25","dehaze"):
        return dataset(task)
    root=Path(load_paths()["data_root"])
    if not root.is_absolute():
        root=REPO_ROOT/root
    return build_dataset("denoise",root/"test/denoise/bsd68",
                         sigma=int(task[7:]),seed_mode="filename")


def main():
    for key in ("S48","teacher"):
        if not json.loads((REPO_ROOT/f"reports/layer_gap/sanity_{key}.json").read_text())["pass"]:
            raise RuntimeError("sanity gate failed")
    free,_=torch.cuda.mem_get_info()
    if free<8*1024**3:
        raise RuntimeError(f"GPU free {free/2**30:.1f} GiB < 8 GiB")
    torch.set_num_threads(8)
    t=load_teacher(teacher_checkpoint("all_in_one"),device="cuda")
    haze=json.loads((REPO_ROOT/"reports/dehaze_brightness/gt_haze.json").read_text())["sots_gt"]
    baseline=json.loads((REPO_ROOT/"reports/layer_gap/gap_budget_teacher.json").read_text())["tasks"]
    result={"protocol":"For each FreModule, bypass only out*para1 while retaining the learned y*para2 scale; all other modules intact. Frozen checkpoint, same full rain/BSD sets and 91 clear-GT SOTS images as A1.","modules":{}}
    start=time.monotonic()
    for key in ("fre1","fre2","fre3"):
        module=getattr(t.net,key)
        h=module.register_forward_hook(lambda m,inputs,_out:inputs[1]*m.para2)
        scores={}
        try:
            with torch.no_grad():
                for task in ("derain","denoise15","denoise25","denoise50","dehaze"):
                    vals=[]
                    for name,xc,yc in get_dataset(task):
                        if task=="dehaze" and haze[name.split("_")[0]]>.15:
                            continue
                        p=t(xc[None].cuda())[0].float().cpu().permute(1,2,0).numpy()
                        vals.append(psnr(p,yc.permute(1,2,0).numpy(),ADAIR_DEFAULT))
                    avg=sum(vals)/len(vals)
                    scores[task]={"n":len(vals),"psnr":avg,"dpsnr":avg-baseline[task]["mean_psnr"]}
                    print(key,task,scores[task]["dpsnr"],flush=True)
        finally:
            h.remove()
        result["modules"][key]={"para1_absmax":float(module.para1.abs().max()),
                                "para2_mean":float(module.para2.mean()),"tasks":scores}
    result["runtime_s"]=time.monotonic()-start
    out=REPO_ROOT/"reports/layer_gap/frequency_ablation_scaled.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
