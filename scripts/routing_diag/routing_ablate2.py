"""routing_ablate2.py -- MAGNITUDE-MATCHED MDTA routing ablation.

Pass 1 (routing_ablate.py) showed that A is close to uniform, so `A @ v` is
close to a channel-MEAN and is ~sqrt(C) smaller than v itself. Any surrogate
that changes that norm produces a scale shock, not a structural measurement --
exactly the -20.236 dB FMoM failure mode.

So here every surrogate output is rescaled, per output channel, to the norm the
UNMODIFIED attention would have produced:

    o_f = A  @ v ;  o_m = A' @ v
    out = o_m * ||o_f[i,:]|| / ||o_m[i,:]||       (per b, head, channel i)

That preserves the pathway's magnitude EXACTLY and changes only the DIRECTION,
i.e. only which mixture of channels each output channel receives.

  identity_nm    out_i proportional to v_i, with the true per-channel magnitude
                 handed to it for free. This is a strictly-better-than-SCA
                 diagonal gate: no routing, oracle gains.  <-- THE SCA CONDITION
  diag_scaled_nm algebraically identical to identity_nm (the diagonal scale
                 cancels under per-row norm matching); run to confirm.
  row_mean_nm    every output channel gets the same direction (uniform mix),
                 with correct per-channel magnitudes. rank-1 routing.
  shuffle_nm     A's entries permuted within each row: same entry distribution,
                 wrong channel pairing.
  static_glob_nm dataset-mean A (content-independent routing).
  static_task_nm per-task mean A (oracle task label, content-independent).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import torch
import torch.nn.functional as F
import yaml
from einops import rearrange

from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
import net.model as M

import routing_ablate as RA          # reuse _transform / SPECS / mean-A loader

DEV = RA.DEV
STATE = RA.STATE


def _attn_forward_nm(self, x):
    b, c, h, w = x.shape
    qkv = self.qkv_dwconv(self.qkv(x))
    q, k, v = qkv.chunk(3, dim=1)
    q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)

    mode = STATE["mode"]
    if mode == "full":
        out = attn @ v
    else:
        base = mode[:-3] if mode.endswith("_nm") else mode
        attn2 = RA._transform(attn, base, self._routing_name)
        o_f = attn @ v
        o_m = attn2 @ v
        if mode.endswith("_nm"):
            scale = (o_f.norm(dim=-1, keepdim=True)
                     / o_m.norm(dim=-1, keepdim=True).clamp_min(1e-12))
            out = o_m * scale
            if STATE["magrec"] is not None and len(STATE["magrec"].get(self._routing_name, ())) < 30:
                with torch.no_grad():
                    # cosine between the true and the surrogate direction,
                    # per output channel -- the quantity the ablation destroys
                    cs = F.cosine_similarity(o_f, o_m, dim=-1).mean().item()
                    STATE["magrec"].setdefault(self._routing_name, []).append(cs)
        else:
            out = o_m
    out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                    head=self.num_heads, h=h, w=w)
    return self.project_out(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="identity_nm,diag_scaled_nm,row_mean_nm,"
                                       "shuffle_nm,static_glob_nm,static_task_nm")
    ap.add_argument("--out", default="/tmp/routing_ablate_nm_results.json")
    ap.add_argument("--meanA", default="/tmp/routing_meanA.pt")
    args = ap.parse_args()

    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])
    teacher = RA.make_teacher()               # registers _routing_name, patches
    M.Attention.forward = _attn_forward_nm    # then override with the nm version
    print("teacher:", teacher, flush=True)

    modes = args.modes.split(",")
    if any("static" in m for m in modes):
        RA.MEAN_A.update(torch.load(args.meanA))
        print("loaded mean-A from", args.meanA, flush=True)

    out_path = Path(args.out)
    allres = json.loads(out_path.read_text()) if out_path.exists() else {}
    for mode in modes:
        print("== %s ==" % mode, flush=True)
        allres[mode] = RA.run_condition(teacher, data_root, mode, magrec=True)
        out_path.write_text(json.dumps(allres, indent=1))
    print("wrote", out_path)
