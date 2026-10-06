"""Where does FOLD-NAF fail on dehaze?  CPU, full-resolution SOTS-clean subset + small noise/rain sets.

Models: FOLD-NAF 39k, S11-FL 69k (working FL head, later iteration), S11-W24-KD 90k (direct head).
Per image: PSNR, error split into the field band (P_lo e, 1/16 bilinear space) and the layer band, the MSE a
per-image per-channel DC / affine correction would remove, brightness bias, contrast ratio, haze density (beta).
FOLD only: path ablations (field-only, layer-only, global token off), field saturation, learned vs target field.
"""
import copy, glob, json, os, re, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/minura/fyp-adair-distill"); os.chdir("/home/minura/fyp-adair-distill")
from src.train.train import build_model
from src.data.datasets import load_rgb_uint8, to_tensor
from src.data.degradations import add_gaussian_noise
from src.models.fold import fl_targets, p_lo
torch.set_num_threads(8)
D = os.path.dirname(os.path.abspath(__file__))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]); m.load_state_dict(ck.get("ema", ck["model"]) if False else ck["model"]); m.eval()
    return m, ck["iteration"]


models = {"FOLD-NAF": os.path.join(D, "fold_naf_39k.pth"), "S11-FL": os.path.join(D, "s11fl_69k.pth"),
          "S11-W24-KD": "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"}
psnr = lambda a, b: float(10 * torch.log10(1 / F.mse_loss(a.clamp(0, 1), b).clamp_min(1e-12)))
mse = lambda a, b: float(F.mse_loss(a, b))


def pad16(x):
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="reflect"), (h, w)


root = "data/test"
haze = sorted(glob.glob(f"{root}/dehaze/sots_clean/input/*"))[::5]            # 85 of 424
tgt_of = lambda p: glob.glob(f"{root}/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0]
rain = sorted(glob.glob(f"{root}/derain/rain100L/input/*"))[::10]
noise = sorted(glob.glob(f"{root}/denoise/bsd68/*"))[::7]

res = {}
for name, path in models.items():
    m, it = load(path)
    fold = name == "FOLD-NAF"
    if fold:
        m_ng = copy.deepcopy(m)                                                    # global token off
        torch.nn.init.zeros_(m_ng.g_head.weight); torch.nn.init.zeros_(m_ng.g_head.bias)
    rows = []
    for p in haze:
        x, y = to_tensor(load_rgb_uint8(p))[None], to_tensor(load_rgb_uint8(tgt_of(p)))[None]
        hh, ww = min(x.shape[-2], y.shape[-2]), min(x.shape[-1], y.shape[-1]); x, y = x[..., :hh, :ww], y[..., :hh, :ww]
        with torch.no_grad():
            o = m(x).clamp(0, 1)
        e = o - y
        xp, _ = pad16(e); elo = p_lo(xp)[..., :hh, :ww]                              # field band of the error
        dc = e.mean((2, 3), keepdim=True)                                          # per-image per-channel DC
        # per-image per-channel affine fit of the output to the target
        om, ym = o.mean((2, 3), keepdim=True), y.mean((2, 3), keepdim=True)
        g = ((o - om) * (y - ym)).mean((2, 3), keepdim=True) / ((o - om).pow(2).mean((2, 3), keepdim=True) + 1e-8)
        aff = ym + g * (o - om)
        beta = float(re.findall(r"_([\d.]+)\.\w+$", os.path.basename(p))[0])
        r = {"img": os.path.basename(p), "beta": beta, "A": float(os.path.basename(p).split("_")[1]),
             "psnr": psnr(o, y), "input": psnr(x, y), "mse": mse(o, y), "mse_lo": mse(elo, 0 * elo),
             "dc_gain_db": psnr(o - dc, y) - psnr(o, y), "aff_gain_db": psnr(aff, y) - psnr(o, y),
             "bright_bias": float(e.mean()), "contrast_ratio": float(o.std() / y.std()),
             "dark_bias": float((o.min(1)[0] - y.min(1)[0]).mean())}
        if hasattr(m, "last_fields") and m.last_fields is not None:
            f = m.last_fields; a, d, L = f["a"][..., :hh, :ww], f["d"][..., :hh, :ww], f["L"][..., :hh, :ww]
            mu = F.interpolate(F.avg_pool2d(pad16(x)[0], 16), scale_factor=16, mode="bilinear",
                               align_corners=False)[..., :hh, :ww]
            r.update(field_only=psnr(mu + d + a * (x - mu), y), layer_only=psnr(x - L, y),
                     a_mean=float(a.mean()), a_p99=float(a.flatten().quantile(0.99)), L_rms=float(L.pow(2).mean().sqrt()))
            xp, _ = pad16(x); yp, _ = pad16(y)
            t = fl_targets(xp, yp)                                                  # GT-derived target field
            a_t = t["a"][..., :hh, :ww]
            r.update(a_target_mean=float(a_t.mean()), a_ratio=float((a / a_t).mean()),
                     d_err=float((d - t["d"][..., :hh, :ww]).abs().mean()))
        if fold:
            zmax = m.z_max
            with torch.no_grad():
                o_ng = m_ng(x).clamp(0, 1)
            r["global_off_drop"] = psnr(o, y) - psnr(o_ng, y)
            r["a_at_max"] = float((m.last_fields["a"] > m.a_max * 0.98).float().mean())
            r["d_sat"] = float((m.last_fields["d"].abs() > 0.95 * m.d_max).float().mean())
        rows.append(r)
    other = {}
    for task, items in (("rain", rain), ("noise", noise)):
        ps, am = [], []
        for p in items:
            if task == "noise":
                c = load_rgb_uint8(p); x = to_tensor(add_gaussian_noise(c, 25, filename=os.path.basename(p)))[None]
                y = to_tensor(c)[None]
            else:
                x, y = to_tensor(load_rgb_uint8(p))[None], to_tensor(load_rgb_uint8(p.replace("/input/", "/target/")))[None]
            with torch.no_grad():
                o = m(x)
            ps.append(psnr(o, y))
            if getattr(m, "last_fields", None) is not None:
                am.append(float(m.last_fields["a"].mean()))
        other[task] = {"psnr": float(np.mean(ps)), "a_mean": float(np.mean(am)) if am else None}
    res[name] = {"iteration": it, "haze": rows, **other}
    H = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "img"}
    print(f"\n== {name} @ {it}  haze n={len(rows)}")
    print("  " + "  ".join(f"{k} {v:.4f}" for k, v in H.items()))
    print("  lo-band share of MSE %.3f" % (np.sum([r["mse_lo"] for r in rows]) / np.sum([r["mse"] for r in rows])))
    for lo, hi in ((0, 0.1), (0.1, 0.16), (0.16, 0.3)):
        sel = [r["psnr"] for r in rows if lo <= r["beta"] < hi]
        print(f"  beta [{lo},{hi}) n={len(sel)} psnr {np.mean(sel) if sel else float('nan'):.3f}")
    print("  rain", other["rain"], " noise", other["noise"])
json.dump(res, open(os.path.join(D, "diag.json"), "w"), indent=1)
print("wrote", os.path.join(D, "diag.json"))
