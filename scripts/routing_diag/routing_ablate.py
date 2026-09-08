"""routing_ablate.py -- causal ablation of AdaIR's MDTA channel routing.

Patches net.model.Attention.forward so the post-softmax attention matrix A
(shape b,head,C,C; each ROW sums to 1) can be replaced by a structure-destroying
surrogate BEFORE `out = A @ v`, then scores the teacher on the three clean sets
with the locked src/eval/evaluate.py harness.

Conditions (what each preserves is stated in the report):
  full         A unchanged.
  identity     A = I.                       row mass 1, no mixing, no scaling.
  diag_renorm  keep diag(A), renormalise each row to sum 1.  (== identity for a
               row-stochastic A; computed literally and asserted, not assumed.)
  diag_scaled  A' = diag(a), a_i = C * A_ii / sum_j A_jj.   TOTAL mass preserved
               (sum A' = sum A = C); keeps the diagonal's per-channel
               selectivity, removes all routing.  <-- the SCA analogue.
  row_mean     A'_ij = mean_j A_ij = 1/C.   row mass 1; all selectivity gone.
  shuffle      each row's entries randomly permuted. row mass 1 AND the exact
               entry distribution preserved; only the channel PAIRING destroyed.
  static_glob  A replaced by that module's dataset-mean A (all tasks pooled).
               routing structure kept, content-dependence removed.
  static_task  A replaced by that module's per-task mean A (oracle task label).
  cca_identity MDTA untouched; the FreModule Chanel_Cross_Attention A = I.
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

DEV = "cuda" if torch.cuda.is_available() else "cpu"
STATE = {"mode": "full", "task": None, "collect": None, "shuffle_ctr": 0,
         "magrec": None}
MEAN_A: dict = {}          # key -> {module_name -> tensor(head,C,C)}


# ---------------------------------------------------------------- transforms
def _transform(A: torch.Tensor, mode: str, name: str) -> torch.Tensor:
    """A: (b,head,C,C), rows sum to 1."""
    C = A.shape[-1]
    if mode == "full":
        return A
    if mode == "identity":
        return torch.eye(C, device=A.device, dtype=A.dtype).expand_as(A)
    if mode == "diag_renorm":
        d = torch.diagonal(A, dim1=-2, dim2=-1)              # (b,head,C)
        P = torch.diag_embed(d)
        return P / P.sum(-1, keepdim=True).clamp_min(1e-12)
    if mode == "diag_scaled":
        d = torch.diagonal(A, dim1=-2, dim2=-1)
        a = C * d / d.sum(-1, keepdim=True).clamp_min(1e-12)  # sum_i a_i = C
        return torch.diag_embed(a)
    if mode == "row_mean":
        return A.mean(-1, keepdim=True).expand_as(A)
    if mode == "shuffle":
        g = torch.Generator(device=A.device)
        g.manual_seed(1234567 + STATE["shuffle_ctr"])
        STATE["shuffle_ctr"] += 1
        idx = torch.argsort(torch.rand(A.shape, device=A.device, generator=g), dim=-1)
        return torch.gather(A, -1, idx)
    if mode in ("static_glob", "static_task"):
        key = "GLOBAL" if mode == "static_glob" else STATE["task"]
        return MEAN_A[key][name].to(A.device, A.dtype).unsqueeze(0).expand_as(A)
    if mode == "cca_identity":
        return A
    raise ValueError("unknown mode " + repr(mode))


def _attn_forward(self, x):
    b, c, h, w = x.shape
    qkv = self.qkv_dwconv(self.qkv(x))
    q, k, v = qkv.chunk(3, dim=1)
    q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    attn = (q @ k.transpose(-2, -1)) * self.temperature
    attn = attn.softmax(dim=-1)

    name = self._routing_name
    if STATE["collect"] is not None:
        acc = STATE["collect"].setdefault(name, [0, None])
        a0 = attn.detach().float().mean(0).cpu()          # (head,C,C)
        acc[1] = a0 if acc[1] is None else acc[1] + a0
        acc[0] += 1

    mode = STATE["mode"]
    attn2 = attn if mode in ("full", "cca_identity") else _transform(attn, mode, name)

    if (STATE["magrec"] is not None and attn2 is not attn
            and len(STATE["magrec"].get(name, ())) < 30):
        with torch.no_grad():
            o_f = (attn @ v)
            o_m = (attn2 @ v)
            r = (o_m.norm() / o_f.norm().clamp_min(1e-12)).item()
            STATE["magrec"].setdefault(name, []).append(r)

    out = attn2 @ v
    out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                    head=self.num_heads, h=h, w=w)
    return self.project_out(out)


def _cca_forward(self, x, y):
    assert x.shape == y.shape
    b, c, h, w = x.shape
    q = self.q_dwconv(self.q(x))
    kv = self.kv_dwconv(self.kv(y))
    k, v = kv.chunk(2, dim=1)
    q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_head)
    k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_head)
    v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_head)
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    attn = (q @ k.transpose(-2, -1)) * self.temperature
    attn = attn.softmax(dim=-1)
    if STATE["mode"] == "cca_identity":
        C = attn.shape[-1]
        attn = torch.eye(C, device=attn.device, dtype=attn.dtype).expand_as(attn)
    out = attn @ v
    out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                    head=self.num_head, h=h, w=w)
    return self.project_out(out)


# ---------------------------------------------------------------- harness
def make_teacher():
    t = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
    n = 0
    for name, m in t.net.named_modules():
        if isinstance(m, M.Attention):
            m._routing_name = name
            n += 1
    assert n == 44, "expected 44 MDTA modules, found %d" % n
    M.Attention.forward = _attn_forward
    M.Chanel_Cross_Attention.forward = _cca_forward
    return t


SPECS = [("denoise", "test/denoise/bsd68", dict(sigma=15, seed_mode="filename"), "denoise_s15"),
         ("denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename"), "denoise_s25"),
         ("denoise", "test/denoise/bsd68", dict(sigma=50, seed_mode="filename"), "denoise_s50"),
         ("derain", "test/derain/rain100L", {}, "derain"),
         ("dehaze", "test/dehaze/sots_clean", {}, "dehaze")]


def run_condition(teacher, data_root, mode, magrec=False):
    STATE["mode"] = mode
    STATE["shuffle_ctr"] = 0
    STATE["magrec"] = {} if magrec else None
    res = {}
    for task, rel, kw, label in SPECS:
        STATE["task"] = task
        ds = build_dataset(task, data_root / rel, **kw)

        def model_fn(x):
            try:
                return teacher(x)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return teacher.forward_tiled(x)

        t0 = time.time()
        r = evaluate(model_fn, iter(ds), name=mode + "/" + label,
                     config=ADAIR_DEFAULT, device=DEV, keep_per_image=True)
        res[label] = {"psnr": r.psnr, "ssim": r.ssim, "n": r.n_images,
                      "per_image": {d["name"]: d["psnr"] for d in r.per_image},
                      "sec": time.time() - t0}
        print("  %-12s %-12s n=%4d PSNR=%8.4f SSIM=%.4f (%.0fs)"
              % (mode, label, r.n_images, r.psnr, r.ssim, time.time() - t0),
              flush=True)
    res["denoise"] = {"psnr": sum(res["denoise_s%d" % s]["psnr"] for s in (15, 25, 50)) / 3,
                      "ssim": sum(res["denoise_s%d" % s]["ssim"] for s in (15, 25, 50)) / 3,
                      "n": res["denoise_s25"]["n"]}
    res["mean"] = {"psnr": (res["denoise"]["psnr"] + res["derain"]["psnr"]
                            + res["dehaze"]["psnr"]) / 3}
    if magrec:
        res["_mag"] = {k: sum(v) / len(v) for k, v in STATE["magrec"].items()}
    return res


def collect_mean_A(teacher, data_root, n_per_task=24):
    """Deterministic evenly-spread subsample; mean post-softmax A per module."""
    STATE["mode"] = "full"
    out = {}
    per_task_specs = {
        "denoise": [("test/denoise/bsd68", dict(sigma=s, seed_mode="filename")) for s in (15, 25, 50)],
        "derain": [("test/derain/rain100L", {})],
        "dehaze": [("test/dehaze/sots_clean", {})],
    }
    for task, specs in per_task_specs.items():
        STATE["collect"] = {}
        got = 0
        k = max(1, n_per_task // len(specs))
        for rel, kw in specs:
            ds = build_dataset(task, data_root / rel, **kw)
            n = len(ds)
            stride = max(1, n // k)
            taken = 0
            for i, (name, deg, clean) in enumerate(ds):
                if i % stride:
                    continue
                if taken >= k:
                    break
                with torch.no_grad():
                    teacher(deg.unsqueeze(0).to(DEV))
                taken += 1
                got += 1
        out[task] = {kk: (v[1] / v[0]) for kk, v in STATE["collect"].items()}
        print("  mean-A collected task=%s images=%d modules=%d"
              % (task, got, len(out[task])), flush=True)
    STATE["collect"] = None
    keys = list(out["denoise"].keys())
    out["GLOBAL"] = {k: (out["denoise"][k] + out["derain"][k] + out["dehaze"][k]) / 3
                     for k in keys}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="full,identity,diag_renorm,diag_scaled,row_mean,shuffle")
    ap.add_argument("--out", default="/tmp/routing_ablate_results.json")
    ap.add_argument("--meanA", default="/tmp/routing_meanA.pt")
    ap.add_argument("--n_meanA", type=int, default=24)
    args = ap.parse_args()

    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])
    teacher = make_teacher()
    print("teacher:", teacher, flush=True)

    modes = args.modes.split(",")
    if any(m.startswith("static") for m in modes):
        p = Path(args.meanA)
        if p.exists():
            MEAN_A.update(torch.load(p))
            print("loaded mean-A from", p, flush=True)
        else:
            MEAN_A.update(collect_mean_A(teacher, data_root, args.n_meanA))
            torch.save(MEAN_A, p)
            print("saved mean-A to", p, flush=True)

    out_path = Path(args.out)
    allres = json.loads(out_path.read_text()) if out_path.exists() else {}
    for mode in modes:
        print("== %s ==" % mode, flush=True)
        allres[mode] = run_condition(teacher, data_root, mode,
                                     magrec=(mode != "full"))
        out_path.write_text(json.dumps(allres, indent=1))
    print("wrote", out_path)
