"""Where, in frequency, does our PSNR gap to the teacher actually live?

Every block this project has built reweights feature bands linearly, and the ORACLE for
that whole family is +0.68 dB dehaze / +0.87 dB derain. So the family is capped below our
noise floor and no amount of repair inside it can contribute anything.

The question never asked: PSNR is MSE, MSE is the integral of the error spectrum
(Parseval), so the gap to the teacher decomposes EXACTLY into frequency bands. Measuring
that decomposition says which bands hold the recoverable dB, and therefore whether any
frequency method can help and where to aim it.

Reports, per task, the radially-binned error power of student and teacher, and the share of
the total student-minus-teacher MSE excess contributed by each band. That share IS the
available dB, band by band.
"""
import glob, os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import numpy as np, torch, yaml
from PIL import Image
from src.models.student_v3 import build_student_v3
from src.models.teacher_wrapper import load_teacher

NB = 6
def radial_bins(H, W, nb=NB, dev="cuda"):
    fy = torch.fft.fftfreq(H, device=dev).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=dev).view(1, -1)
    r = (fy ** 2 + fx ** 2).sqrt() / 0.7071
    return (r.clamp(0, .999) * nb).long()

def err_spectrum(e, idx, nb=NB):
    """Band-wise error power. Parseval: sum over bands == mean squared error."""
    E = torch.fft.fft2(e.mean(1))
    p = (E.real ** 2 + E.imag ** 2) / (e.shape[-1] * e.shape[-2])
    out = torch.zeros(nb, device=e.device)
    for b in range(nb):
        out[b] = p[:, idx == b].sum() / (e.shape[-1] * e.shape[-2]) / e.shape[0]
    return out

arch = yaml.safe_load(open("configs/train/s11_w24_kd.yaml"))["arch"]
st = build_student_v3(arch)
ck = glob.glob("runs/s11_w24_kd/*/*/last.pth")[0]
sd = torch.load(ck, map_location="cpu", weights_only=False)
st.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.get("model", sd).items()},
                   strict=False)
st = st.cuda().eval()
te = load_teacher("weights_stable/models/adair3d.ckpt", device="cuda")
print("  student %s" % ck.split("/")[1])

def load(p, n=128):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    a = a[:n, :n]
    if a.shape[0] < n or a.shape[1] < n:
        return None
    return torch.from_numpy(a).permute(2, 0, 1)[None].cuda()

g = torch.Generator(device="cuda").manual_seed(0)
TASKS = {
    "derain": [(p, p.replace("/input/", "/target/"), 0.0)
               for p in sorted(glob.glob("data/test/derain/rain100L/input/*"))[:24]],
    "dehaze": [(p, None, 0.0)
               for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[:24]],
    "denoise": [(p, p, 25 / 255) for p in sorted(glob.glob("data/test/denoise/bsd68/*"))[:24]],
}
print("\n  %-8s %-9s %s" % ("task", "who", "  ".join("b%d" % b for b in range(NB))))
for task, items in TASKS.items():
    es = et = None
    idx = None
    n = 0
    for xin, xgt, sig in items:
        if xgt is None:
            base = os.path.basename(xin).split("_")[0]
            c = glob.glob("data/test/dehaze/sots_clean/target/%s*" % base)
            if not c:
                continue
            xgt = c[0]
        clean = load(xgt)
        if clean is None:
            continue
        deg = load(xin) if sig == 0 else (clean + sig * torch.randn(clean.shape, device="cuda", generator=g)).clamp(0, 1)
        if deg is None or deg.shape != clean.shape:
            continue
        if idx is None:
            idx = radial_bins(clean.shape[-2], clean.shape[-1])
        with torch.no_grad():
            ys = st(deg).clamp(0, 1)
            yt = te(deg.float()).clamp(0, 1)
        a = err_spectrum(ys - clean, idx); b = err_spectrum(yt - clean, idx)
        es = a if es is None else es + a
        et = b if et is None else et + b
        n += 1
    if not n:
        print("  %-8s no pairs" % task); continue
    es, et = es / n, et / n
    gap = es - et
    tot = gap.sum().clamp_min(1e-12)
    print("  %-8s %-9s %s" % (task, "student", "  ".join("%6.4f" % v for v in es.tolist())))
    print("  %-8s %-9s %s" % ("", "teacher", "  ".join("%6.4f" % v for v in et.tolist())))
    print("  %-8s %-9s %s" % ("", "share%", "  ".join("%5.1f%%" % (100 * v / tot) for v in gap.tolist())))
    tp = 10 * np.log10(1.0 / es.sum().item()); tt = 10 * np.log10(1.0 / et.sum().item())
    print("  %-8s %-9s student %.2f dB, teacher %.2f dB, gap %.2f dB  (n=%d)\n"
          % ("", "PSNR", tp, tt, tt - tp, n))
print("  bands: b0 = lowest frequency ... b%d = highest (radial, Nyquist-normalised)" % (NB - 1))
