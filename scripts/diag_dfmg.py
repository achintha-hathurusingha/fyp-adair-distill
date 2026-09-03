"""Diagnose the trained DFMG block: is the frequency MINING actually doing anything?

Three questions, each with a falsifiable answer:
  Q1 ADAPTIVITY  -- do the per-band gains alpha vary ACROSS INPUTS? If the std of
                    alpha across images is ~0, the block has collapsed to a STATIC
                    filter and the whole "mining" premise is inert at runtime.
  Q2 DEGRADATION -- do the gains differ BY DEGRADATION TYPE? That is the actual
                    "degradation-adaptive" claim. If noise/rain/haze produce the
                    same alpha, the block is not selecting per degradation.
  Q3 BANK DRIFT  -- has the learned bank kept the oriented band-pass structure it
                    was initialised with, or has training washed it out?

Control: the same statistics on an UNTRAINED block, so "adaptive" is measured
against what random init already gives, not against zero.
"""
import sys, os, glob
import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
from src.models.student_v3 import build_student_v3

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_PER_TASK = 12
SETS = {
    "denoise": "data/test/denoise/bsd68",
    "derain":  "data/test/derain/rain100L/input",
    "dehaze":  "data/test/dehaze/sots_clean/input",
}

def load_imgs(d, n):
    out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d))[:n]:
        p = os.path.join(d, fn)
        try:
            a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.
        except Exception:
            continue
        a = a[:256, :256]
        if a.shape[0] < 64 or a.shape[1] < 64:
            continue
        out.append(torch.from_numpy(a).permute(2, 0, 1)[None])
    return out

def build(ckpt=None):
    cfg = yaml.safe_load(open("configs/train/b0v3_dfmg.yaml"))["arch"]
    m = build_student_v3(cfg).to(DEV).eval()
    if ckpt:
        d = torch.load(ckpt, map_location=DEV, weights_only=False)
        sd = d.get("model", d)
        sd = {k.replace("module.", ""): v for k, v in sd.items() if hasattr(v, "shape")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print(f"  loaded {ckpt.split('/')[-1]} @it={d.get('iteration')}  "
              f"missing={len(missing)} unexpected={len(unexpected)}")
    return m

def collect_alpha(model, imgs):
    """Return {stage: array (n_imgs, B*C)} of the sigmoid gains."""
    caught = {}
    handles = []
    def mk(name):
        def hook(mod, inp, out):
            caught.setdefault(name, []).append(out.detach().float().flatten(1).cpu().numpy())
        return hook
    for name, gate in model.freq_gates.items():
        handles.append(gate.gate.register_forward_hook(mk(name)))
    with torch.no_grad():
        for x in imgs:
            model(x.to(DEV))
    for h in handles:
        h.remove()
    return {k: np.concatenate(v, 0) for k, v in caught.items()}

def report(tag, model, per_task):
    print(f"\n{'='*66}\n{tag}\n{'='*66}")
    alpha_by_task = {}
    for task, imgs in per_task.items():
        if not imgs:
            continue
        alpha_by_task[task] = collect_alpha(model, imgs)

    stages = sorted(next(iter(alpha_by_task.values())).keys())
    for st in stages:
        allA = np.concatenate([alpha_by_task[t][st] for t in alpha_by_task], 0)
        B = model.freq_gates[st].B
        C = model.freq_gates[st].C
        # Q1: adaptivity = spread across inputs, per channel, averaged
        across = allA.std(0).mean()
        print(f"\n  stage {st}  (C={C}, B={B}, n={allA.shape[0]} imgs)")
        print(f"    alpha mean {allA.mean():.4f}  min {allA.min():.4f}  max {allA.max():.4f}")
        print(f"    Q1 ADAPTIVITY: std ACROSS INPUTS = {across:.5f}"
              f"   {'<-- INERT (static filter)' if across < 0.005 else ''}")
        # per-band mean gain
        per_band = allA.reshape(allA.shape[0], B, C).mean(axis=(0, 2))
        print(f"    per-band mean gain: " + "  ".join(f"b{i}={v:.3f}" for i, v in enumerate(per_band)))
        # Q2: does alpha separate by degradation?
        if len(alpha_by_task) > 1:
            means = {t: alpha_by_task[t][st].reshape(-1, B, C).mean(axis=(0, 2)) for t in alpha_by_task}
            ts = list(means)
            spread = np.max([np.abs(means[a] - means[b]).max()
                             for i, a in enumerate(ts) for b in ts[i+1:]])
            print(f"    Q2 DEGRADATION SEPARATION: max |band-gain difference| between tasks = {spread:.5f}"
                  f"   {'<-- NOT degradation-adaptive' if spread < 0.01 else ''}")
            for t in ts:
                print(f"       {t:<8} " + " ".join(f"{v:.3f}" for v in means[t]))

def bank_drift(model):
    print(f"\n{'='*66}\nQ3 BANK DRIFT (learned vs oriented init)\n{'='*66}")
    from src.models.decoder_freq_mining import _oriented_bandpass_init
    for name, gate in model.freq_gates.items():
        W = gate.bank.weight.detach().float().cpu()
        ref = torch.zeros_like(W)
        _oriented_bandpass_init(ref, gate.B, W.shape[-1])
        w = W.flatten(1); r = ref.flatten(1)
        cos = torch.nn.functional.cosine_similarity(w, r, dim=1)
        C = gate.C
        per_band = [cos[i*C:(i+1)*C].mean().item() for i in range(gate.B)]
        zeromean = [W[i*C:(i+1)*C].mean().item() for i in range(gate.B)]
        print(f"  stage {name}: cos(learned, oriented-init) per band = "
              + "  ".join(f"b{i}={v:+.3f}" for i, v in enumerate(per_band)))
        print(f"            band mean (band-pass should be ~0)      = "
              + "  ".join(f"b{i}={v:+.4f}" for i, v in enumerate(zeromean)))

per_task = {t: load_imgs(d, N_PER_TASK) for t, d in SETS.items()}
print("images loaded: " + ", ".join(f"{t}={len(v)}" for t, v in per_task.items()))

ck = sorted(glob.glob("runs/b0v3_dfmg/*/*/last.pth"), key=os.path.getmtime)[-1]
trained = build(ck)
report("TRAINED DFMG", trained, per_task)
bank_drift(trained)

untrained = build(None)
report("UNTRAINED CONTROL (random init) — what 'adaptive' looks like by chance", untrained, per_task)
