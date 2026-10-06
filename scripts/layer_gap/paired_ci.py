"""Paired image bootstrap intervals for student minus teacher mean PSNR."""
import json

import numpy as np

from src.utils.config import REPO_ROOT


def main():
    root=REPO_ROOT/"reports/layer_gap"
    teacher=json.loads((root/"gap_budget_teacher.json").read_text())["tasks"]
    rng=np.random.default_rng(20261006)
    output={}
    for name in ("S48","S47","S11","S54"):
        student=json.loads((root/f"gap_budget_{name}.json").read_text())["tasks"]
        output[name]={}
        for task in student:
            s=student[task]["rows"]
            t=teacher[task]["rows"]
            if [r["name"] for r in s]!=[r["name"] for r in t]:
                raise ValueError(f"row mismatch: {name}/{task}")
            d=np.array([a["psnr"]-b["psnr"] for a,b in zip(s,t)],dtype=float)
            boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            output[name][task]={"n":len(d),"paired_mean_dpsnr":float(d.mean()),
                                "bootstrap_95_ci":np.quantile(boot,[.025,.975]).tolist(),
                                "student_wins_fraction":float(np.mean(d>0))}
    out=root/"paired_ci.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps({"method":"10,000 paired image bootstrap resamples with replacement; images are resampling units","results":output},indent=2)+"\n")


if __name__=="__main__":
    main()
