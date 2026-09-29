"""Stage 0b (new-teacher): where does the BEST current model still fail, by band?

Runs the AdaIR teacher and decomposes its RESTORATION error (teacher_out - clean) into the
same 6 Nyquist-normalised radial bands as scripts/error_spectrum.py (Parseval-exact). Also
prints the degradation residual (deg - clean) per band for direct comparison. This locates
the remaining HEADROOM a standalone SOTA model must capture.

GPU inference, but tiny (40 imgs/task, 128px). Keep n small to avoid disturbing training.
"""
import glob, os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import numpy as np, torch
from PIL import Image
from src.models.teacher_wrapper import load_teacher

NB = 6
DEV = "cuda"


def radial_bins(H, W, nb=NB, dev=DEV):
    fy = torch.fft.fftfreq(H, device=dev).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=dev).view(1, -1)
    r = (fy ** 2 + fx ** 2).sqrt() / 0.7071
    return (r.clamp(0, .999) * nb).long()


def err_spectrum(e, idx, nb=NB):
    E = torch.fft.fft2(e.mean(1))
    p = (E.real ** 2 + E.imag ** 2) / (e.shape[-1] * e.shape[-2])
    out = torch.zeros(nb, device=e.device)
    for b in range(nb):
        out[b] = p[:, idx == b].sum() / (e.shape[-1] * e.shape[-2]) / e.shape[0]
    return out


def load(p, n=128):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    a = a[:n, :n]
    if a.shape[0] < n or a.shape[1] < n:
        return None
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(DEV)


def derain_pairs(limit=40):
    root = "data/test/derain/rain100L/input"
    if not os.path.isdir(root):
        root = "data/test/derain/demo/input"
    tdir = root.replace("/input", "/target")
    out = []
    for p in sorted(glob.glob(root + "/*"))[:limit]:
        base = os.path.basename(p)
        t = os.path.join(tdir, base)
        if not os.path.exists(t):
            g = glob.glob(os.path.join(tdir, base.split("_")[0] + "*"))
            t = g[0] if g else None
        if t:
            out.append((p, t, None))
    return out


def dehaze_pairs(limit=40):
    out = []
    for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[:limit]:
        base = os.path.basename(p).split("_")[0]
        g = glob.glob("data/test/dehaze/sots_clean/target/%s*" % base)
        if g:
            out.append((p, g[0], None))
    return out


def denoise_pairs(limit=40, sigma=25 / 255):
    return [(p, p, sigma) for p in sorted(glob.glob("data/test/denoise/bsd68/*"))[:limit]]


te = load_teacher("weights_stable/models/adair3d.ckpt", device=DEV)
g = torch.Generator(device=DEV).manual_seed(0)
TASKS = {"derain": derain_pairs(), "dehaze": dehaze_pairs(), "denoise": denoise_pairs()}

print("Stage 0b -- restoration-error radial-band spectrum (AdaIR teacher)")
print("bands: b0 = lowest ... b5 = highest\n")
print("  %-8s %-9s %s" % ("task", "who", "  ".join("b%d" % b for b in range(NB))))
for task, items in TASKS.items():
    ed = et = None
    idx = None
    n = 0
    for xin, xgt, sig in items:
        clean = load(xgt)
        if clean is None:
            continue
        if sig is None:
            deg = load(xin)
        else:
            deg = (clean + sig * torch.randn(clean.shape, device=DEV, generator=g)).clamp(0, 1)
        if deg is None or deg.shape != clean.shape:
            continue
        if idx is None:
            idx = radial_bins(clean.shape[-2], clean.shape[-1])
        with torch.no_grad():
            yt = te(deg.float()).clamp(0, 1)
        d = err_spectrum(deg - clean, idx)
        b = err_spectrum(yt - clean, idx)
        ed = d if ed is None else ed + d
        et = b if et is None else et + b
        n += 1
    if not n:
        print("  %-8s no pairs" % task); continue
    ed, et = ed / n, et / n
    sd = 100 * ed / ed.sum().clamp_min(1e-12)
    se = 100 * et / et.sum().clamp_min(1e-12)
    print("  %-8s %-9s %s" % (task, "degrad%", "  ".join("%5.1f%%" % v for v in sd.tolist())))
    print("  %-8s %-9s %s" % ("", "resterr%", "  ".join("%5.1f%%" % v for v in se.tolist())))
    pt = 10 * np.log10(1.0 / et.sum().item())
    print("  %-8s %-9s teacher restore PSNR %.2f dB   low-two resterr %.1f%%   (n=%d)\n"
          % ("", "PSNR", pt, se[0].item() + se[1].item(), n))
print("  degrad%%  = where the degradation energy sits;  resterr%% = where the teacher STILL fails")
