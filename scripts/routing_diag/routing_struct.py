"""routing_struct.py -- structural measurements on the teacher's MDTA matrices
and the student's SCA vectors.

Outputs (JSON):
  offdiag / effective rank per MDTA module
  task separability (Fisher trace ratio + permutation null + LOO nearest-centroid)
    for: teacher A, student SCA, trivial INPUT-STATISTICS baseline,
    and teacher A / student SCA RESIDUALISED on the input statistics.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from einops import rearrange

from src.models.teacher_wrapper import load_teacher
from src.models.student_v3 import build_student_v3
from src.models.nafnet import NAFBlock
from src.utils.config import teacher_checkpoint
from src.data.datasets import build_dataset
import net.model as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RNG = np.random.default_rng(20260908)
TASKS = ("denoise", "derain", "dehaze")


# ------------------------------------------------------------------ sampling
def sample_images(data_root, n_per_task):
    """Deterministic, evenly spread across each set. Returns list of
    (task, name, degraded_tensor)."""
    out = []
    specs = {
        "denoise": [("test/denoise/bsd68", dict(sigma=s, seed_mode="filename"))
                    for s in (15, 25, 50)],
        "derain": [("test/derain/rain100L", {})],
        "dehaze": [("test/dehaze/sots_clean", {})],
    }
    for task, sl in specs.items():
        per = n_per_task // len(sl)
        for rel, kw in sl:
            ds = build_dataset(task, data_root / rel, **kw)
            n = len(ds)
            stride = max(1, n // per)
            taken = 0
            for i, (name, deg, clean) in enumerate(ds):
                if i % stride or taken >= per:
                    continue
                out.append((task, "%s|%s|%s" % (task, rel, name), deg))
                taken += 1
    return out


def input_stats(x: torch.Tensor) -> np.ndarray:
    """Trivial per-image statistics an SCA (or anything) gets for free.
    3 channel means, 3 channel stds, mean gradient magnitude, dark-channel mean."""
    v = x[0]
    mu = v.mean(dim=(1, 2))
    sd = v.std(dim=(1, 2))
    gx = (v[:, :, 1:] - v[:, :, :-1]).abs().mean()
    gy = (v[:, 1:, :] - v[:, :-1, :]).abs().mean()
    dark = -F.max_pool2d(-v.min(0, keepdim=True)[0].unsqueeze(0), 15, 1, 7).mean()
    return torch.cat([mu, sd, gx.view(1), gy.view(1), dark.view(1)]).cpu().numpy()


# ------------------------------------------------------------------ metrics
def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """trace(S_B)/(K-1) over trace(S_W)/(N-K). Dimension-agnostic SNR."""
    K = len(set(y.tolist()))
    N = X.shape[0]
    mu = X.mean(0)
    sb = sw = 0.0
    for c in sorted(set(y.tolist())):
        Xc = X[y == c]
        muc = Xc.mean(0)
        sb += len(Xc) * float(((muc - mu) ** 2).sum())
        sw += float(((Xc - muc) ** 2).sum())
    return (sb / (K - 1)) / max(sw / (N - K), 1e-30)


def loo_centroid_acc(X: np.ndarray, y: np.ndarray) -> float:
    classes = sorted(set(y.tolist()))
    ok = 0
    for i in range(X.shape[0]):
        m = np.ones(X.shape[0], bool)
        m[i] = False
        cents = np.stack([X[m & (y == c)].mean(0) for c in classes])
        d = ((cents - X[i]) ** 2).sum(1)
        ok += int(classes[int(d.argmin())] == y[i])
    return ok / X.shape[0]


def residualise(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Remove everything a linear function of the input statistics explains."""
    Z1 = np.concatenate([np.ones((Z.shape[0], 1)), (Z - Z.mean(0)) / (Z.std(0) + 1e-12)], 1)
    beta, *_ = np.linalg.lstsq(Z1, X, rcond=None)
    return X - Z1 @ beta


def compress(X: np.ndarray) -> np.ndarray:
    """Lossless for every quantity used below. Centring + an economy SVD gives
    coordinates in which all pairwise Euclidean distances and both scatter
    traces are EXACTLY preserved, with dimension <= N instead of C^2*heads."""
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U * S


def separability(X: np.ndarray, y: np.ndarray, Z: np.ndarray | None = None,
                 n_perm: int = 200) -> dict:
    X = np.asarray(X, np.float64)
    d_in = X.shape[1]
    if Z is not None:
        X = residualise(X, np.asarray(Z, np.float64))
    if X.shape[1] > X.shape[0]:
        X = compress(X)
    R = fisher_ratio(X, y)
    null = np.array([fisher_ratio(X, RNG.permutation(y)) for _ in range(n_perm)])
    return {"R": R, "R_null_med": float(np.median(null)),
            "R_over_null": R / max(float(np.median(null)), 1e-30),
            "p_perm": float((1 + (null >= R).sum()) / (1 + n_perm)),
            "loo_acc": loo_centroid_acc(X, y), "dim_in": int(d_in),
            "dim": int(X.shape[1]), "n": int(X.shape[0])}


# ------------------------------------------------------------------ teacher
def teacher_features(data_root, samples):
    t = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
    temps = {}
    for name, m in t.net.named_modules():
        if isinstance(m, M.Attention):
            m._routing_name = name
            temps[name] = [float(v) for v in m.temperature.detach().flatten().cpu()]

    store = {}

    def patched(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        store.setdefault(self._routing_name, []).append(
            attn.detach()[0].float().cpu().numpy())
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)
        return self.project_out(out)

    M.Attention.forward = patched
    for task, name, deg in samples:
        with torch.no_grad():
            t(deg.unsqueeze(0).to(DEV))
    return {k: np.stack(v) for k, v in store.items()}, temps   # (N, head, C, C)


def struct_stats(A: np.ndarray) -> dict:
    """A: (N, head, C, C), rows sum to 1."""
    N, H, C, _ = A.shape
    diag = np.diagonal(A, axis1=-2, axis2=-1)                  # (N,H,C)
    diag_mass = diag.mean(-1)                                  # frac of row mass on self
    fro2 = (A ** 2).sum((-2, -1))
    offdiag_energy = 1.0 - (diag ** 2).sum(-1) / np.maximum(fro2, 1e-30)

    U = np.full((C, C), 1.0 / C)
    dev_rel = np.sqrt(((A - U) ** 2).sum((-2, -1)) / ((U ** 2).sum()))
    sub = A.reshape(N * H, C, C)
    sub_s = sub[RNG.choice(N * H, size=min(256, N * H), replace=False)]
    s = np.linalg.svd(sub_s, compute_uv=False)                 # (M,C)
    pr = (s.sum(-1) ** 2) / np.maximum((s ** 2).sum(-1), 1e-30)
    e = np.cumsum(s ** 2, -1) / np.maximum((s ** 2).sum(-1, keepdims=True), 1e-30)
    n90 = (e < 0.90).sum(-1) + 1
    sd = np.linalg.svd(sub_s - U, compute_uv=False)
    prd = (sd.sum(-1) ** 2) / np.maximum((sd ** 2).sum(-1), 1e-30)
    ed = np.cumsum(sd ** 2, -1) / np.maximum((sd ** 2).sum(-1, keepdims=True), 1e-30)
    n90d = (ed < 0.90).sum(-1) + 1
    return {"C": C, "heads": H,
            "diag_mass_mean": float(diag_mass.mean()),
            "diag_mass_std": float(diag_mass.std()),
            "offdiag_mass_mean": float(1 - diag_mass.mean()),
            "uniform_diag_mass": 1.0 / C,
            "offdiag_energy_mean": float(offdiag_energy.mean()),
            "rel_dev_from_uniform": float(dev_rel.mean()),
            "part_ratio_mean": float(pr.mean()),
            "n90_mean": float(n90.mean()),
            "part_ratio_dev_mean": float(prd.mean()),
            "n90_dev_mean": float(n90d.mean())}


# ------------------------------------------------------------------ student
def student_features(ckpt_path, samples, weights="ema"):
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = d["config"]["model"]
    m = build_student_v3(cfg).to(DEV).eval()
    sd = d[weights]
    sd = {k.replace("module.", ""): v for k, v in sd.items() if torch.is_tensor(v)}
    inc = m.load_state_dict(sd, strict=False)
    if inc.missing_keys or inc.unexpected_keys:
        raise RuntimeError("student load: %d missing, %d unexpected: %s / %s"
                           % (len(inc.missing_keys), len(inc.unexpected_keys),
                              inc.missing_keys[:4], inc.unexpected_keys[:4]))
    store = {}
    handles = []

    def mk(nm):
        def hook(mod, inp, out):
            store.setdefault(nm, []).append(out.detach()[0].flatten().float().cpu().numpy())
        return hook

    n_sca = 0
    for nm, mod in m.named_modules():
        if isinstance(mod, NAFBlock):
            handles.append(mod.sca.register_forward_hook(mk(nm + ".sca")))
            n_sca += 1
    for task, name, deg in samples:
        with torch.no_grad():
            m(deg.unsqueeze(0).to(DEV))
    for h in handles:
        h.remove()
    dof = {nm: int(store[nm][0].shape[0]) for nm in store}
    return ({k: np.stack(v) for k, v in store.items()}, dof, d.get("iteration"),
            sum(p.numel() for p in m.parameters()), n_sca)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_task", type=int, default=30)
    ap.add_argument("--ckpt", default="/home/minura/fyp-adair-distill/runs/s11_w24_kd/"
                    "S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth")
    ap.add_argument("--weights", default="ema")
    ap.add_argument("--out", default="/tmp/routing_struct.json")
    args = ap.parse_args()

    paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])
    samples = sample_images(data_root, args.n_per_task)
    y = np.array([TASKS.index(s[0]) for s in samples])
    Z = np.stack([input_stats(s[2].unsqueeze(0).to(DEV)) for s in samples])
    print("samples:", len(samples), {t: int((y == i).sum()) for i, t in enumerate(TASKS)},
          "input-stat dim", Z.shape[1], flush=True)

    res = {"n_samples": len(samples), "per_task": args.n_per_task,
           "sample_names": [s[1] for s in samples]}

    # trivial baseline
    res["baseline_inputstats"] = separability(Z, y)
    print("INPUT-STATS baseline:", res["baseline_inputstats"], flush=True)

    # teacher
    TA, temps = teacher_features(data_root, samples)
    res["mdta_temperatures"] = temps
    res["teacher_modules"] = {}
    for nm in sorted(TA, key=lambda s: list(TA).index(s)):
        A = TA[nm]
        st = struct_stats(A)
        st["temperature"] = temps.get(nm)
        X = A.reshape(A.shape[0], -1)
        st["sep_raw"] = separability(X, y)
        st["sep_resid"] = separability(X, y, Z)
        # what a DIAGONAL gate could carry vs what only routing can carry
        C = st["C"]
        Ad = np.diagonal(A, axis1=-2, axis2=-1).reshape(A.shape[0], -1)
        off = ~np.eye(C, dtype=bool)
        Ao = A[:, :, off].reshape(A.shape[0], -1)
        st["sep_diag_only"] = separability(Ad, y, Z)
        st["sep_offdiag_only"] = separability(Ao, y, Z)
        res["teacher_modules"][nm] = st
        print("  T %-26s T=%.2f offdM=%.4f(u%.4f) devU=%.3f PR=%.2f/%d PRdev=%.2f "
              "| R raw %.2f p=%.3f -> resid %.2f p=%.3f loo %.2f->%.2f "
              "| diag %.2f/%.2f off %.2f/%.2f"
              % (nm, np.mean(st["temperature"]), st["offdiag_mass_mean"],
                 st["uniform_diag_mass"], st["rel_dev_from_uniform"],
                 st["part_ratio_mean"], st["C"], st["part_ratio_dev_mean"],
                 st["sep_raw"]["R"], st["sep_raw"]["p_perm"],
                 st["sep_resid"]["R"], st["sep_resid"]["p_perm"],
                 st["sep_raw"]["loo_acc"], st["sep_resid"]["loo_acc"],
                 st["sep_diag_only"]["R"], st["sep_diag_only"]["loo_acc"],
                 st["sep_offdiag_only"]["R"], st["sep_offdiag_only"]["loo_acc"]),
              flush=True)
    del TA
    torch.cuda.empty_cache()

    # student
    SA, dof, it, npar, n_sca = student_features(args.ckpt, samples, args.weights)
    res["student"] = {"ckpt": args.ckpt, "weights": args.weights, "iteration": it,
                      "params": npar, "n_nafblocks": n_sca, "modules": {}}
    for nm in SA:
        X = SA[nm]
        res["student"]["modules"][nm] = {
            "C": dof[nm], "diag_dof": dof[nm], "full_mix_dof": dof[nm] ** 2,
            "sep_raw": separability(X, y), "sep_resid": separability(X, y, Z)}
        s = res["student"]["modules"][nm]
        print("  S %-28s C=%3d R=%.2f->%.2f loo=%.2f/%.2f"
              % (nm, s["C"], s["sep_raw"]["R"], s["sep_resid"]["R"],
                 s["sep_raw"]["loo_acc"], s["sep_resid"]["loo_acc"]), flush=True)

    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)
