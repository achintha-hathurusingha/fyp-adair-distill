"""Oracle for the field + layer student (reports/field_layer/): how much of each degradation can a
SMOOTH per-pixel affine field  J ~= a(x) * I + c(x)  remove?  Upper bound: it fits the field to
the CLEAN target, so it measures what the decomposition can represent, not what is learnable.

Field = guided-filter closed form (He et al.), per RGB channel, guide = the degraded channel,
window 2r+1, eps 1e-4 on [0,1] intensities; then optionally reduced to a 1/16 grid and bilinearly
upsampled (the form a low-resolution field path would actually emit).

    python scripts/affine_oracle.py            # writes reports/field_layer/oracle.json
"""
import glob, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import numpy as np
from scipy.ndimage import uniform_filter, zoom

from src.data.datasets import load_rgb_uint8
from src.data.degradations import add_gaussian_noise
from src.utils.config import load_paths

ROOT = Path(load_paths()["data_root"]); ROOT = ROOT if ROOT.is_absolute() else REPO / ROOT
RADII, EPS, GRID = (4, 8, 16, 32), 1e-4, 16


def psnr(x, y):
    return float(10 * np.log10(1.0 / max(np.mean((np.clip(x, 0, 1) - y) ** 2), 1e-12)))


def field(I, J, r):
    """Smooth affine field per channel. Returns (a, c) HxWx3."""
    s = 2 * r + 1
    f = lambda z: uniform_filter(z, size=(s, s, 1), mode="reflect")
    mI, mJ = f(I), f(J)
    a = (f(I * J) - mI * mJ) / (f(I * I) - mI * mI + EPS)
    c = mJ - a * mI
    return f(a), f(c)


def to_grid(z, g=GRID):
    h, w, _ = z.shape
    hh, ww = max(1, h // g), max(1, w // g)
    small = z[: hh * g, : ww * g].reshape(hh, g, ww, g, 3).mean(axis=(1, 3))
    big = zoom(small, (h / hh, w / ww, 1), order=1)
    return big[:h, :w]


def pairs():
    sots = ROOT / "test/dehaze/sots_clean"
    tgt = {Path(p).stem.split("_")[0]: p for p in glob.glob(str(sots / "target/*"))}
    yield "dehaze (SOTS-clean)", [(p, tgt[Path(p).stem.split("_")[0]]) for p in
                                  sorted(glob.glob(str(sots / "input/*"))) if Path(p).stem.split("_")[0] in tgt]
    r = ROOT / "test/derain/rain100L"
    yield "derain (Rain100L)", [(p, str(r / "target" / Path(p).name)) for p in sorted(glob.glob(str(r / "input/*")))]
    for sg in (15, 25, 50):
        yield f"denoise sigma {sg}", [("noise", p, sg) for p in sorted(glob.glob(str(ROOT / "test/denoise/bsd68/*")))]


def load(item):
    if item[0] == "noise":
        _, p, sg = item
        c = load_rgb_uint8(p)
        return add_gaussian_noise(c, sg, filename=Path(p).name).astype(np.float64) / 255, c.astype(np.float64) / 255
    return load_rgb_uint8(item[0]).astype(np.float64) / 255, load_rgb_uint8(item[1]).astype(np.float64) / 255


def main():
    out = {}
    print(f"{'set':22s} {'n':>4s} {'input':>7s} " + " ".join(f"{'r=' + str(r):>7s}" for r in RADII)
          + f" {'r16@1/16':>9s}  {'MSE removed (r16@1/16)':>22s}")
    for name, items in pairs():
        rows = []
        for it in items:
            I, J = load(it)
            if I.shape != J.shape:
                h, w = min(I.shape[0], J.shape[0]), min(I.shape[1], J.shape[1])
                I, J = I[:h, :w], J[:h, :w]
            row = {"input": psnr(I, J)}
            for r in RADII:
                a, c = field(I, J, r)
                row[f"r{r}"] = psnr(a * I + c, J)
                if r == 16:
                    ag, cg = to_grid(a), to_grid(c)
                    Jg = ag * I + cg
                    row["r16_grid"] = psnr(Jg, J)
                    row["mse_removed"] = 1 - np.mean((np.clip(Jg, 0, 1) - J) ** 2) / np.mean((I - J) ** 2)
            rows.append(row)
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[name] = {"n": len(rows), **m}
        print(f"{name:22s} {len(rows):4d} {m['input']:7.2f} " + " ".join(f"{m['r' + str(r)]:7.2f}" for r in RADII)
              + f" {m['r16_grid']:9.2f}  {100 * m['mse_removed']:21.1f}%", flush=True)
    Path("reports/field_layer").mkdir(parents=True, exist_ok=True)
    Path("reports/field_layer/oracle.json").write_text(json.dumps(out, indent=1))
    print("wrote reports/field_layer/oracle.json")


if __name__ == "__main__":
    main()
