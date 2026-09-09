"""spec_matrix.py -- the full model x dataset matrix for reports/specialist_economics.md.

Uses the LOCKED harness (src/eval/evaluate.py, ADAIR_DEFAULT), exactly as
Trainer._validate_multitask does. Trainer.validate() swaps EMA weights in
(trainer.py:652, :697) before calling the harness, so EVERY number a run
reports in history.json is an EMA number. To stay comparable we evaluate EMA
here too, and record raw as a control for a couple of arms.

Writes ONLY to /tmp. Touches no repo file.
"""
from __future__ import annotations
import sys, os, json, glob, time, traceback
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch, yaml
from pathlib import Path

from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.train.train import build_model
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint

DATA = Path("/home/minura/fyp-adair-distill/data")
OUT  = Path("/tmp/spec_matrix_results.json")
DEV  = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- datasets
DSETS = [
    ("denoise_s15", "denoise", "test/denoise/bsd68", {"sigma": 15, "seed_mode": "filename"}),
    ("denoise_s25", "denoise", "test/denoise/bsd68", {"sigma": 25, "seed_mode": "filename"}),
    ("denoise_s50", "denoise", "test/denoise/bsd68", {"sigma": 50, "seed_mode": "filename"}),
    ("rain100L",    "derain",  "test/derain/rain100L", {}),
    ("sots_clean",  "dehaze",  "test/dehaze/sots_clean", {}),
    ("a0000", "derain", "test/derain/rain100L_a0000", {}),
    ("a0225", "derain", "test/derain/rain100L_a0225", {}),
    ("a0450", "derain", "test/derain/rain100L_a0450", {}),
    ("a0675", "derain", "test/derain/rain100L_a0675", {}),
    ("a0900", "derain", "test/derain/rain100L_a0900", {}),
]

def g(pat):
    h = sorted(glob.glob(str(Path("/home/minura/fyp-adair-distill")/pat)))
    return h[-1] if h else None

# ---------------------------------------------------------------- model registry
# (label, kind, spec, weights)
MODELS = [
    ("TEACHER-adair3d",        "teacher", "all_in_one", "raw"),
    # --- generalists (multi-task) ---
    ("GEN S11-W24-KD s0 90k",  "ckpt", g("runs/s11_w24_kd/*/*/last.pth"), "ema"),
    ("GEN S11-W24-KD s0 90k [RAW]", "ckpt", g("runs/s11_w24_kd/*/*/last.pth"), "raw"),
    ("GEN S11-W24-KD s1 last", "ckpt", g("runs/s11_w24_kd_s1/*/*/last.pth"), "ema"),
    ("GEN S11-W24-KD s2 last", "ckpt", g("runs/s11_w24_kd_s2/*/*/last.pth"), "ema"),
    ("GEN S11-W24-GT s0 last", "ckpt", g("runs/s11_w24_gt/*/*/last.pth"), "ema"),
    ("GEN DERAIN-W50 w16 90k", "ckpt", g("runs/derain_w50/*/*/last.pth"), "ema"),
    ("GEN S21-DLW w24 18k",    "ckpt", g("runs/s21_dlw/*/*/last.pth"), "ema"),
    # --- derain specialists ---
    ("SPEC DERAIN-ONLY-KD w16 best45k", "ckpt", g("runs/derain_only_kd/*/*/best.pth"), "ema"),
    ("SPEC DERAIN-ONLY-KD w16 last90k", "ckpt", g("runs/derain_only_kd/*/*/last.pth"), "ema"),
    ("SPEC DERAIN-ONLY w16 s0 best24k", "ckpt", g("runs/derain_only/*/*/best.pth"), "ema"),
    ("SPEC DERAIN-ONLY w16 s0 last39k", "ckpt", g("runs/derain_only/*/*/last.pth"), "ema"),
    ("SPEC DERAIN-ONLY w16 s1 best27k", "ckpt", g("runs/derain_only_s1/*/*/best.pth"), "ema"),
    ("SPEC DERAIN-ONLY w16 s1 last90k", "ckpt", g("runs/derain_only_s1/*/*/last.pth"), "ema"),
    ("SPEC S22-DR1T-W24 18k [LIVE]",    "ckpt", "/tmp/spec_s22_snapshot.pth", "ema"),
    # --- old single-task arms trained with a LEAKED val root (re-scored clean here) ---
    ("SPEC M-DERAIN w16 (demo-val)",    "ckpt", g("runs/demo_derain/*/*/last.pth"), "ema"),
    ("SPEC M-DERAIN-KD w16 (demo-val)", "ckpt", g("runs/demo_derain_kd/*/*/last.pth"), "ema"),
    ("SPEC M-DEHAZE w16 (demo-val)",    "ckpt", g("runs/demo_dehaze/M-DEHAZE/M-DEHAZE_seed0*/last.pth"), "ema"),
    ("SPEC M-DEHAZE-KD w16 (demo-val)", "ckpt", g("runs/demo_dehaze_kd/M-DEHAZE-KD/M-DEHAZE-KD_seed0*/last.pth"), "ema"),
    ("SPEC M-DEHAZE-KD-FEAT w16 (demo-val)", "ckpt", g("runs/1p5b/M-DEHAZE-KD-FEAT/*/last.pth"), "ema"),
    ("SPEC M-DEHAZE-ECA w16 (demo-val)", "ckpt", g("runs/1p5b/M-DEHAZE-ECA/*/last.pth"), "ema"),
]

def apply_ema(model, ck):
    """Exactly Trainer.EMA.copy_to (trainer.py:63-70)."""
    sd = ck["ema"]
    dt = next(model.parameters()).dtype
    model.load_state_dict({**model.state_dict(),
                           **{k: v.to(dt) for k, v in sd.items()}}, strict=False)

def load_student(path, weights):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"])
    m.load_state_dict(ck["model"])
    if weights == "ema":
        assert "ema" in ck and ck["ema"], f"{path}: no EMA in checkpoint"
        apply_ema(m, ck)
    m.eval().to(DEV)
    meta = {"iteration": ck.get("iteration"),
            "params": sum(p.numel() for p in m.parameters()),
            "width": ck["config"].get("model", {}).get("width"),
            "tasks": sorted((ck["config"].get("data", {}).get("tasks") or {}).keys()),
            "val_root_cfg": ck["config"].get("eval", {}),
            "config_source": ck["config"].get("config_source")}
    return m, meta

results = json.load(open(OUT)) if OUT.exists() else {}

for label, kind, spec, weights in MODELS:
    if spec is None:
        print(f"[SKIP] {label}: no checkpoint on disk", flush=True); continue
    if label in results and results[label].get("_complete"):
        print(f"[HAVE] {label}", flush=True); continue
    print(f"\n===== {label}  ({weights})  {spec}", flush=True)
    try:
        if kind == "teacher":
            t = load_teacher(teacher_checkpoint(spec), device=DEV)
            def fn(x, t=t):
                try:
                    return t(x)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); return t.forward_tiled(x)
            meta = {"checkpoint": str(teacher_checkpoint(spec))}
        else:
            m, meta = load_student(spec, weights)
            meta["checkpoint"] = str(spec)
            def fn(x, m=m):
                try:
                    return m(x)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    return m(x.cpu().to(DEV))
        meta["weights"] = weights
        row = {"_meta": meta}
        for dname, task, rel, kw in DSETS:
            root = DATA/rel
            if not root.exists():
                row[dname] = None; continue
            t0 = time.time()
            ds = build_dataset(task, root, **kw)
            r = evaluate(fn, iter(ds), name=dname, config=ADAIR_DEFAULT,
                         device=DEV, keep_per_image=False)
            row[dname] = {"psnr": r.psnr, "ssim": r.ssim, "n": r.n_images}
            print(f"   {dname:<12} psnr={r.psnr:8.4f} ssim={r.ssim:.4f} n={r.n_images:4d} ({time.time()-t0:.0f}s)", flush=True)
        d = [row[f"denoise_s{s}"]["psnr"] for s in (15,25,50) if row.get(f"denoise_s{s}")]
        row["denoise"] = sum(d)/len(d) if d else None
        row["_complete"] = True
        results[label] = row
        json.dump(results, open(OUT, "w"), indent=2)
        del fn
        if kind != "teacher": del m
        else: del t
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[FAIL] {label}: {e}", flush=True)
        traceback.print_exc()
        results[label] = {"_error": str(e)}
        json.dump(results, open(OUT, "w"), indent=2)
        torch.cuda.empty_cache()

print(f"\nwrote {OUT}")
