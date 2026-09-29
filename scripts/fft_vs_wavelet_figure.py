"""Fourier spectrum vs Haar wavelet: the same images seen both ways.

Part 1  one Rain100L test scene (clean target) under clean / rain / noise s25 / haze /
        rain+noise / haze+noise: the image, its spectrum, the spectrum of what the
        degradation ADDED (degraded - clean), and the wavelet mosaic of both.
Part 2  the leftover error (output - clean) of the teacher, S11-W24-KD seed 0 and S13-DW
        on the rainy version of that scene, seen both ways.

Luminance only. Wavelet = orthonormal Haar, 3 levels, the src/losses/wavelet.py convention
used by the residual diagnostics: H = row difference (horizontal structure),
V = column difference (vertical structure), D = diagonal. Mosaic layout per level:
[[coarser, V], [H, D]]. Haze is synthetic and uniform (t = 0.6, A = 0.9) so every column
shows the same scene.

    python scripts/fft_vs_wavelet_figure.py [--name rain-016]
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.datasets import load_rgb_uint8, to_tensor          # noqa: E402
from src.data.degradations import add_gaussian_noise             # noqa: E402
from src.losses.wavelet import haar_subbands                     # noqa: E402
from src.utils.config import load_paths, teacher_checkpoint      # noqa: E402

J = 3
OUT = REPO / "reports" / "residual_localisation"
STUDENTS = {"S11-W24-KD (s0)": "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
            "S13-DW": "runs/s13_dw/S13-DW/S13-DW_seed0_20260905_155340/last.pth"}
BANDS = [f"L{j}{o}" for j in range(1, J + 1) for o in "HVD"] + [f"LL{J}"]


def lum(x):                                   # HWC float -> HW
    return x.mean(axis=2)


def spectrum(y):
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(y))))


def fft_low_share(y, cut=0.125):             # energy share at radial freq < cut cycles/px
    P = np.abs(np.fft.fft2(y)) ** 2
    fy = np.fft.fftfreq(y.shape[0])[:, None]
    fx = np.fft.fftfreq(y.shape[1])[None, :]
    return float(P[np.sqrt(fx ** 2 + fy ** 2) < cut].sum() / P.sum())


def bands(y):
    return {k: v[0, 0].numpy() for k, v in haar_subbands(torch.from_numpy(y)[None, None].double(), J).items()}


def band_shares(b):
    e = {k: float((v ** 2).sum()) for k, v in b.items()}
    t = sum(e.values())
    return {"V": sum(e[f"L{j}V"] for j in range(1, J + 1)) / t,
            "H": sum(e[f"L{j}H"] for j in range(1, J + 1)) / t,
            "LL": e[f"LL{J}"] / t, "L1": sum(e[f"L1{o}"] for o in "HVD") / t}


def mosaic(b, vmax=None):
    """Wavelet mosaic. vmax=None: each band stretched on its own (for images).
    vmax=dict: shared per-band scale, so columns are comparable (for residuals)."""
    ll = b[f"LL{J}"]
    A = (ll - ll.min()) / (np.ptp(ll) + 1e-12) if vmax is None else np.abs(ll) / vmax[f"LL{J}"]
    for j in range(J, 0, -1):
        def nz(k):
            v = np.abs(b[k])
            return np.clip(v / (vmax[k] if vmax else np.percentile(v, 99.5) + 1e-12), 0, 1)
        A = np.block([[A, nz(f"L{j}V")], [nz(f"L{j}H"), nz(f"L{j}D")]])
    return np.clip(A, 0, 1)


def shared_vmax(band_dicts):
    return {k: max(np.percentile(np.abs(b[k]), 99.5) for b in band_dicts) + 1e-12 for k in BANDS}


def draw(ax, img, title=None, cmap=None, vmin=None, vmax=None, note=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    if note:
        ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=7, color="white",
                bbox=dict(facecolor="black", alpha=0.6, pad=1.5, edgecolor="none"))


def part1(name, root):
    clean = load_rgb_uint8(root / "target" / f"{name}.png")
    rain = load_rgb_uint8(root / "input" / f"{name}.png")
    haze = np.clip(clean.astype(np.float64) * 0.6 + 255 * 0.9 * 0.4, 0, 255).round().astype(np.uint8)
    fn = f"{name}.png"
    imgs = {"clean": clean, "rain": rain, "noise s25": add_gaussian_noise(clean, 25, filename=fn),
            "haze": haze, "rain + noise": add_gaussian_noise(rain, 25, filename=fn),
            "haze + noise": add_gaussian_noise(haze, 25, filename=fn)}
    f = {k: v.astype(np.float64) / 255 for k, v in imgs.items()}
    c = lum(f["clean"])
    res = {k: lum(v) - c for k, v in f.items()}
    rb = {k: bands(v) for k, v in res.items() if k != "clean"}
    rv = shared_vmax(list(rb.values()))
    rs_max = max(np.percentile(spectrum(v), 99.9) for k, v in res.items() if k != "clean")
    fig, axs = plt.subplots(5, 6, figsize=(18, 12.5))
    rows = ["image", "spectrum of image\n(log |F|, like the screenshot)",
            "spectrum of what the\ndegradation ADDED", "wavelet mosaic of image\n(3-level Haar)",
            "wavelet mosaic of what\nthe degradation ADDED"]
    for i, k in enumerate(imgs):
        draw(axs[0, i], imgs[k], k)
        s = spectrum(lum(f[k]))
        draw(axs[1, i], (s - s.min()) / np.ptp(s), cmap="magma")
        draw(axs[3, i], mosaic(bands(lum(f[k]))), cmap="gray")
        if k == "clean":
            for r in (2, 4):
                axs[r, i].imshow(np.zeros_like(c), cmap="gray"); axs[r, i].set_xticks([]); axs[r, i].set_yticks([])
                axs[r, i].text(0.5, 0.5, "nothing added", ha="center", va="center", color="w", transform=axs[r, i].transAxes)
            continue
        draw(axs[2, i], spectrum(res[k]), cmap="magma", vmin=0, vmax=rs_max,
             note=f"energy at periods > 8 px: {100 * fft_low_share(res[k]):.0f}%")
        sh = band_shares(rb[k])
        draw(axs[4, i], mosaic(rb[k], rv), cmap="inferno",
             note=f"V {100 * sh['V']:.0f}%  H {100 * sh['H']:.0f}%  LL {100 * sh['LL']:.0f}%  L1 {100 * sh['L1']:.0f}%")
    for r, lab in enumerate(rows):
        axs[r, 0].set_ylabel(lab, fontsize=9)
    fig.suptitle(f"Part 1 - what each degradation adds to {name}, seen by Fourier vs Haar wavelet\n"
                 "mosaic layout per level: [[coarser, V (vertical structure)], [H (horizontal structure), D]]; "
                 "shared scales in rows 3 and 5", fontsize=11)
    fig.tight_layout()
    p = OUT / "fft_vs_wavelet_degradations.png"
    fig.savefig(p, dpi=105); plt.close(fig)
    return p


@torch.no_grad()
def part2(name, root):
    from src.models.teacher_wrapper import load_teacher
    from src.train.train import build_model
    torch.set_num_threads(8)
    clean_u = load_rgb_uint8(root / "target" / f"{name}.png")
    rain_u = load_rgb_uint8(root / "input" / f"{name}.png")
    x = to_tensor(rain_u)[None]
    clean = clean_u.astype(np.float64) / 255
    outs = {"AdaIR teacher": load_teacher(str(teacher_checkpoint("all_in_one")), device="cpu")(x)}
    for label, p in STUDENTS.items():
        ck = torch.load(REPO / p, map_location="cpu", weights_only=False)
        m = build_model(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
        outs[label] = m(x)
    errs = {"rain (input - clean)": lum(rain_u.astype(np.float64) / 255) - lum(clean)}
    psnr = {}
    for k, o in outs.items():
        y = o[0].clamp(0, 1).permute(1, 2, 0).double().numpy()
        errs[k] = lum(y) - lum(clean)
        psnr[k] = 10 * np.log10(1 / np.mean((y - clean) ** 2))
    d = np.abs(rain_u.astype(np.float64) / 255 - clean).max(axis=2)
    mask = F.max_pool2d(torch.from_numpy((d > 8 / 255).astype(np.float64))[None, None], 3, 1, 1)[0, 0].numpy() > 0
    model_keys = [k for k in errs if k in outs]
    emax = max(np.percentile(np.abs(errs[k]), 99.5) for k in model_keys)
    smax = max(np.percentile(spectrum(errs[k]), 99.9) for k in model_keys)
    bv = shared_vmax([bands(errs[k]) for k in model_keys])
    fig, axs = plt.subplots(3, 4, figsize=(16, 9.5))
    for i, (k, e) in enumerate(errs.items()):
        is_model = k in outs
        on = float((e[mask] ** 2).sum() / (e ** 2).sum())
        title = k + (f"  |  {psnr[k]:.2f} dB" if is_model else "")
        draw(axs[0, i], np.abs(e), title, cmap="inferno", vmin=0, vmax=emax if is_model else None,
             note=f"{100 * on:.0f}% of this error is on rain pixels ({100 * mask.mean():.0f}% of image)")
        draw(axs[1, i], spectrum(e), cmap="magma", vmin=0, vmax=smax if is_model else None,
             note=f"energy at periods > 8 px: {100 * fft_low_share(e):.0f}%")
        sh = band_shares(bands(e))
        draw(axs[2, i], mosaic(bands(e), bv if is_model else None), cmap="inferno",
             note=f"V {100 * sh['V']:.0f}%  H {100 * sh['H']:.0f}%  LL {100 * sh['LL']:.0f}%  L1 {100 * sh['L1']:.0f}%")
    for r, lab in enumerate(["|error| (location)", "spectrum of error", "wavelet mosaic of error"]):
        axs[r, 0].set_ylabel(lab, fontsize=9)
    fig.suptitle(f"Part 2 - leftover error on {name}: Fourier vs Haar wavelet "
                 "(model columns share one colour scale per row; first column is the rain itself, own scale)",
                 fontsize=11)
    fig.tight_layout()
    p = OUT / "fft_vs_wavelet_errors.png"
    fig.savefig(p, dpi=105); plt.close(fig)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rain-016")
    a = ap.parse_args()
    root = Path(load_paths()["data_root"])
    root = (root if root.is_absolute() else REPO / root) / "test" / "derain" / "rain100L"
    print(part1(a.name, root))
    print(part2(a.name, root))
