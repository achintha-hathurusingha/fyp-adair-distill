"""Where does the residual degradation remain?  Diagnostics D1-D4 of
reports/residual_localisation/lit_review.md section 6.

Inference only, CPU, no training. Per task and model it records, per image:
  gate  harness PSNR/SSIM (src.eval.evaluate.psnr_ssim), and our own MSE-PSNR,
        which must agree before anything below is believed
  D1    derain: squared error split into rain-mask pixels vs background
        (Gu et al., NeurIPS 2023), two masks
  D2    orthonormal Haar decomposition of the error, J=4 (the harness crops to a
        multiple of 16), 13 bands; Parseval makes band energies sum EXACTLY to the
        MSE. Raw, and after removing a per-image global gain+offset ("veil").
        Per band: least squares  e_b ~ alpha*d_b + beta*g_b  with d = degraded-GT
        (alpha > 0: degradation left behind) and g = GT (beta < 0: detail lost)
  D3    error by ground-truth complexity terciles (flat / mid / textured), and on
        dehaze by degradation-magnitude terciles (light / mid / dense haze)
  D4    SSIM luminance / contrast / structure means (7x7 uniform, AdaIR convention)

  python scripts/residual_diagnostics.py [--limit N] [--tasks derain ...]
  python scripts/residual_diagnostics.py --summarize
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.datasets import build_dataset            # noqa: E402
from src.eval import evaluate as ev                     # noqa: E402
from src.utils.config import load_paths, teacher_checkpoint  # noqa: E402

OUT = REPO / "reports" / "residual_localisation"
SETS = {"denoise": "test/denoise/bsd68", "derain": "test/derain/rain100L",
        "dehaze": "test/dehaze/sots_clean"}
STUDENTS = {
    "S11-s0": "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    "S11-s1": "runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth",
    "S11-s2": "runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth",
    "S21-DLW": "runs/s21_dlw/S21-DLW/S21-DLW_seed0_20260909_162648/last.pth",
    "S22-DR1T": "runs/s22_dr1t_w24/S22-DR1T-W24/S22-DR1T-W24_seed0_20260909_162629/last.pth",
    "S13-DW": "runs/s13_dw/S13-DW/S13-DW_seed0_20260905_155340/last.pth",
    "S47-WAVSUB": "runs/1p5b/S47-WAVSUB/S47-WAVSUB_seed0_20260927_175446/last.pth",
}
PLAN = {"denoise": ["teacher", "S11-s0", "S11-s1", "S11-s2", "S13-DW", "S47-WAVSUB"],
        "derain": ["teacher", "S11-s0", "S11-s1", "S11-s2", "S21-DLW", "S22-DR1T", "S13-DW",
                   "S47-WAVSUB"],
        "dehaze": ["teacher", "S11-s0", "S11-s1", "S11-s2", "S13-DW", "S47-WAVSUB"]}
# compared band-by-band against S11-s0 (same seed 0, same recipe otherwise)
PAIRED = ["S13-DW", "S47-WAVSUB"]
# recorded clean re-scores (raw weights) that the gate must reproduce
RECORDED = {("teacher", "denoise"): 31.4568, ("teacher", "derain"): 38.6412,
            ("teacher", "dehaze"): 30.0719, ("S11-s0", "denoise"): 31.1580,
            ("S11-s0", "derain"): 36.2222, ("S11-s0", "dehaze"): 30.3717,
            ("S11-s1", "derain"): 36.0584, ("S11-s1", "dehaze"): 29.8106,
            ("S11-s2", "derain"): 36.1418, ("S11-s2", "dehaze"): 29.8130}
BANDS = [f"L{j}{o}" for j in range(1, 5) for o in "HVD"] + ["LL4"]


def load_models(names, device="cpu"):
    from src.models.teacher_wrapper import load_teacher
    from src.train.train import build_model
    models, info = {}, {}
    for n in names:
        if n == "teacher":
            p = teacher_checkpoint("all_in_one")
            models[n] = load_teacher(str(p), device=device)
            info[n] = {"ckpt": str(p)}
        else:
            ck = torch.load(REPO / STUDENTS[n], map_location="cpu", weights_only=False)
            m = build_model(ck["config"])
            m.load_state_dict(ck["model"])
            models[n] = m.eval().to(device)
            info[n] = {"ckpt": STUDENTS[n], "iteration": ck.get("iteration")}
    return models, info


def haar(x, J=4):
    """Orthonormal 2-D Haar, J levels. H = row difference (horizontal structures),
    V = column difference (vertical structures, e.g. near-vertical rain), D diagonal."""
    out, a = {}, x
    for j in range(1, J + 1):
        p, q = a[:, 0::2, 0::2], a[:, 0::2, 1::2]
        r, s = a[:, 1::2, 0::2], a[:, 1::2, 1::2]
        out[f"L{j}H"] = (p + q - r - s) / 2
        out[f"L{j}V"] = (p - q + r - s) / 2
        out[f"L{j}D"] = (p - q - r + s) / 2
        a = (p + q + r + s) / 2
    out[f"LL{J}"] = a
    return out


def regress(e, d, g):
    e, d, g = e.reshape(-1), d.reshape(-1), g.reshape(-1)
    dd, gg, dg, ed, eg, ee = d @ d, g @ g, d @ g, e @ d, e @ g, e @ e
    det = dd * gg - dg * dg
    if ee <= 0 or det <= 1e-12 * max(float(dd * gg), 1e-30):
        return [float("nan")] * 3
    a = (ed * gg - eg * dg) / det
    b = (eg * dd - ed * dg) / det
    res = ee - 2 * a * ed - 2 * b * eg + a * a * dd + 2 * a * b * dg + b * b * gg
    return [float(a), float(b), float(1 - res / ee)]


def smooth(m, k=7):
    return F.avg_pool2d(F.pad(m[None, None], (k // 2,) * 4, mode="reflect"), k, 1)[0, 0]


def terciles(m):
    v = m.reshape(-1)
    if v.numel() > 4_000_000:
        v = v[:: v.numel() // 4_000_000 + 1]
    q1, q2 = torch.quantile(v.float(), torch.tensor([1 / 3, 2 / 3])).double()
    return (m > q1).long() + (m > q2).long()


def strata_energy(e2map, lab, n):
    return [float(e2map[lab == k].sum() / n) for k in range(3)]


def lcs(y, g, win=7, C1=1e-4, C2=9e-4):
    X, Y = y[:, None], g[:, None]
    f = lambda t: F.avg_pool2d(t, win, 1)                 # valid region == skimage crop
    ux, uy = f(X), f(Y)
    k = win * win / (win * win - 1)                       # skimage sample covariance
    vx, vy = k * (f(X * X) - ux * ux), k * (f(Y * Y) - uy * uy)
    vxy = k * (f(X * Y) - ux * uy)
    l = (2 * ux * uy + C1) / (ux * ux + uy * uy + C1)
    cs = (2 * vxy + C2) / (vx + vy + C2)
    sx, sy = vx.clamp_min(0).sqrt(), vy.clamp_min(0).sqrt()
    c = (2 * sx * sy + C2) / (vx + vy + C2)
    s = (vxy + C2 / 2) / (sx * sy + C2 / 2)
    return {"l": float(l.mean()), "c": float(c.mean()), "s": float(s.mean()),
            "cs": float(cs.mean()), "ssim": float((l * cs).mean())}


@torch.no_grad()
def run(tasks, limit, device="cpu", only=None):
    root = Path(load_paths()["data_root"])
    root = root if root.is_absolute() else REPO / root
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "diagnostics.json"
    rec = json.loads(path.read_text()) if path.exists() else {"rows": [], "models": {}}
    for task in tasks:
        names = [n for n in PLAN[task] if not only or n in only]
        if not names:
            continue
        models, info = load_models(names, device)
        rec["models"].update(info)
        kw = {"sigma": 25, "seed_mode": "filename"} if task == "denoise" else {}
        rec["rows"] = [r for r in rec["rows"] if not (r["task"] == task and r["model"] in names)]
        cpu_models, n_cpu = {}, 0
        t0 = time.time()
        for i, (name, deg, clean) in enumerate(build_dataset(task, root / SETS[task], **kw)):
            if limit and i >= limit:
                break
            x = deg[None].to(device)
            g = clean.double()
            d = deg.double() - g
            gb, db = haar(g), haar(d)
            n = g.numel()
            cplx = terciles(smooth(torch.sqrt(
                F.pad((g.mean(0)[:, 1:] - g.mean(0)[:, :-1]) ** 2, (0, 1)) +
                F.pad((g.mean(0)[1:] - g.mean(0)[:-1]) ** 2, (0, 0, 0, 1)))))
            degm = terciles(smooth(d.abs().mean(0))) if task == "dehaze" else None
            if task == "derain":
                amax = d.abs().amax(0)
                m_hi = amax > 24 / 255
                m_lo = F.max_pool2d((amax > 8 / 255).double()[None, None], 3, 1, 1)[0, 0] > 0
            for mname in names:
                try:
                    out = models[mname](x).float().cpu()
                except torch.OutOfMemoryError:        # over the per-process cap: this image on CPU
                    torch.cuda.empty_cache()
                    if mname not in cpu_models:
                        cpu_models[mname] = load_models([mname], "cpu")[0][mname]
                    out = cpu_models[mname](x.cpu()).float()
                    n_cpu += 1
                p_h, s_h = ev.psnr_ssim(out[0].permute(1, 2, 0).numpy(),
                                        clean.permute(1, 2, 0).numpy(), ev.ADAIR_DEFAULT)
                y = out[0].double().clamp(0, 1)
                e = y - g
                mse = float((e * e).mean())
                eb = haar(e)
                E = [float((eb[b] ** 2).sum() / n) for b in BANDS]
                assert abs(sum(E) - mse) <= 1e-9 * max(mse, 1e-12) + 1e-15, "Parseval"
                ym, gm = y.mean(), g.mean()
                a = float(((y - ym) * (g - gm)).sum() / ((y - ym) ** 2).sum())
                b = float(gm - a * ym)
                ev_ = a * y + b - g
                evb = haar(ev_)
                row = {"task": task, "model": mname, "name": name,
                       "psnr_h": float(p_h), "ssim_h": float(s_h),
                       "psnr": 10 * math.log10(1 / mse), "mse": mse,
                       "veil_a": a, "veil_b": b, "mse_veil": float((ev_ ** 2).mean()),
                       "E": E, "E_veil": [float((evb[k] ** 2).sum() / n) for k in BANDS],
                       "reg": [regress(eb[k], db[k], gb[k]) for k in BANDS],
                       "cplx": strata_energy((e * e).sum(0), cplx, n),
                       "cplx_veil": strata_energy((ev_ * ev_).sum(0), cplx, n),
                       "lcs": lcs(y, g)}
                if degm is not None:
                    row["degm"] = strata_energy((e * e).sum(0), degm, n)
                    row["degm_veil"] = strata_energy((ev_ * ev_).sum(0), degm, n)
                if task == "derain":
                    e2 = (e * e).sum(0)
                    ri = m_hi[None].expand_as(e)
                    row["d1"] = {"area_hi": float(m_hi.double().mean()),
                                 "area_lo": float(m_lo.double().mean()),
                                 "ER_hi": float(e2[m_hi].sum() / n),
                                 "ER_lo": float(e2[m_lo].sum() / n),
                                 "alpha_R_hi": float((e[ri] @ d[ri]) / (d[ri] @ d[ri]))
                                 if bool(m_hi.any()) else float("nan")}
                rec["rows"].append(row)
            if i % 20 == 0:
                print(f"  {task} {i+1} images  {time.time()-t0:6.0f}s", flush=True)
        path.write_text(json.dumps(rec))
        peak = (f", peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                if str(device).startswith("cuda") else "")
        print(f"  {task} done in {time.time()-t0:.0f}s{peak}; {n_cpu} forwards fell back to CPU", flush=True)
        del models
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()


def summarize():
    rec = json.loads((OUT / "diagnostics.json").read_text())
    R = rec["rows"]
    L = [f"# Residual diagnostics: results\n\nGenerated by `scripts/residual_diagnostics.py`. "
         "Denoise is BSD68 sigma 25; derain Rain100L (100); dehaze SOTS-clean (424). Raw weights.\n"]
    by = {}
    for r in R:
        by.setdefault((r["task"], r["model"]), {})[r["name"]] = r
    L.append("## Gate: our pipeline vs recorded clean re-scores\n\n| task | model | n | harness PSNR | our MSE-PSNR | recorded | SSIM |\n|---|---|---:|---:|---:|---:|---:|")
    for (t, m), rows in by.items():
        v = list(rows.values())
        ph = np.mean([r["psnr_h"] for r in v]); pm = np.mean([r["psnr"] for r in v])
        L.append(f"| {t} | {m} | {len(v)} | {ph:.4f} | {pm:.4f} | {RECORDED.get((m, t), float('nan')):.4f} | {np.mean([r['ssim_h'] for r in v]):.4f} |")

    def cf(S, T, key, idx):
        """mean over images of dB recovered if the student's error in `idx` matched the teacher's"""
        out = []
        for nm, s in S.items():
            t = T[nm]
            ms = sum(s[key]) if key != "cplx" else s["mse"]
            gain = sum(s[key][i] - t[key][i] for i in idx)
            out.append(10 * math.log10(ms / max(ms - gain, 1e-12)))
        return float(np.mean(out))

    for task in ("denoise", "derain", "dehaze"):
        if (task, "teacher") not in by:
            continue
        T = by[(task, "teacher")]
        seeds = [m for m in ("S11-s0", "S11-s1", "S11-s2") if (task, m) in by]
        L.append(f"\n## {task}\n")
        gap = [np.mean([10 * math.log10(by[(task, m)][nm]['mse'] / T[nm]['mse']) for nm in T]) for m in seeds]
        L.append(f"Teacher minus student, mean over images: {np.mean(gap):.3f} dB (seed SD {np.std(gap, ddof=1) if len(gap) > 1 else 0:.3f}).\n")
        for key, title in (("E", "raw error"), ("E_veil", "after removing per-image gain+offset")):
            vg = [np.mean([10 * math.log10(by[(task, m)][nm]['mse'] / by[(task, m)][nm]['mse_veil']) for nm in T]) for m in seeds]
            vt = np.mean([10 * math.log10(T[nm]['mse'] / T[nm]['mse_veil']) for nm in T])
            if key == "E_veil":
                L.append(f"Veil (gain+offset) worth: student {np.mean(vg):.3f} dB, teacher {vt:.3f} dB.\n")
            groups = {"L1 (2 px)": [0, 1, 2], "L2 (4 px)": [3, 4, 5], "L3 (8 px)": [6, 7, 8],
                      "L4 (16 px)": [9, 10, 11], "LL4 (>=16 px)": [12],
                      "H (horizontal structure)": [0, 3, 6, 9], "V (vertical structure)": [1, 4, 7, 10],
                      "D (diagonal)": [2, 5, 8, 11]}
            L.append(f"### D2 wavelet bands, {title}\n\n| band | teacher share | student share | share of excess | dB if student matched teacher here (mean +- SD over seeds) |\n|---|---:|---:|---:|---:|")
            tt = sum(sum(r[key]) for r in T.values())
            for gname, idx in groups.items():
                tsh = sum(sum(r[key][i] for i in idx) for r in T.values()) / tt
                ssh, exs, cfs = [], [], []
                for m in seeds:
                    S = by[(task, m)]
                    st = sum(sum(r[key]) for r in S.values())
                    ssh.append(sum(sum(r[key][i] for i in idx) for r in S.values()) / st)
                    exs.append(sum(sum(S[nm][key][i] - T[nm][key][i] for i in idx) for nm in T) / (st - tt))
                    cfs.append(cf(S, T, key, idx))
                L.append(f"| {gname} | {100*tsh:.1f}% | {100*np.mean(ssh):.1f}% | {100*np.mean(exs):.1f}% | {np.mean(cfs):+.3f} +- {np.std(cfs, ddof=1) if len(cfs) > 1 else 0:.3f} |")
        L.append("\n### D2 per-band regression e_b = alpha*d_b + beta*g_b (median over images)\n\n| band | teacher alpha | student alpha | teacher beta | student beta | student R^2 |\n|---|---:|---:|---:|---:|---:|")
        for bi, bn in enumerate(BANDS):
            ta = np.nanmedian([r["reg"][bi][0] for r in T.values()])
            tb = np.nanmedian([r["reg"][bi][1] for r in T.values()])
            sa = np.nanmean([np.nanmedian([r["reg"][bi][0] for r in by[(task, m)].values()]) for m in seeds])
            sb = np.nanmean([np.nanmedian([r["reg"][bi][1] for r in by[(task, m)].values()]) for m in seeds])
            sr = np.nanmean([np.nanmedian([r["reg"][bi][2] for r in by[(task, m)].values()]) for m in seeds])
            L.append(f"| {bn} | {ta:+.3f} | {sa:+.3f} | {tb:+.3f} | {sb:+.3f} | {sr:.2f} |")
        strata = [("cplx", ["flat", "mid", "textured"])]
        if task == "dehaze":
            strata += [("cplx_veil", ["flat (veil removed)", "mid (veil removed)", "textured (veil removed)"]),
                       ("degm", ["light haze", "mid haze", "dense haze"]),
                       ("degm_veil", ["light haze (veil removed)", "mid haze (veil removed)", "dense haze (veil removed)"])]
        L.append("\n### D3 strata (each tercile is 1/3 of pixels)\n\n| stratum | teacher share | student share | share of excess | dB if student matched teacher here |\n|---|---:|---:|---:|---:|")
        for key, labels in strata:
            tt = sum(sum(r[key]) for r in T.values())
            for k, lab in enumerate(labels):
                ssh, exs, cfs = [], [], []
                for m in seeds:
                    S = by[(task, m)]
                    st = sum(sum(r[key]) for r in S.values())
                    ssh.append(sum(r[key][k] for r in S.values()) / st)
                    exs.append(sum(S[nm][key][k] - T[nm][key][k] for nm in T) / (st - tt))
                    cfs.append(float(np.mean([10 * math.log10(sum(S[nm][key]) / max(sum(S[nm][key]) - S[nm][key][k] + T[nm][key][k], 1e-12)) for nm in T])))
                L.append(f"| {lab} | {100*sum(r[key][k] for r in T.values())/tt:.1f}% | {100*np.mean(ssh):.1f}% | {100*np.mean(exs):.1f}% | {np.mean(cfs):+.3f} |")
        L.append("\n### D4 SSIM components (means)\n\n| model | l | c | s | SSIM | SSIM with l=1 (c*s) |\n|---|---:|---:|---:|---:|---:|")
        for m in ["teacher"] + seeds:
            v = [r["lcs"] for r in by[(task, m)].values()]
            L.append(f"| {m} | {np.mean([q['l'] for q in v]):.4f} | {np.mean([q['c'] for q in v]):.4f} | {np.mean([q['s'] for q in v]):.4f} | {np.mean([q['ssim'] for q in v]):.4f} | {np.mean([q['cs'] for q in v]):.4f} |")
        if task == "derain":
            L.append("\n### D1 rain-mask split (squared-error contribution to MSE)\n\n| model | mask area (>24/255) | error on mask | error off mask | mask area (>8/255, dilated) | error on mask | alpha on mask (leftover rain fraction) |\n|---|---:|---:|---:|---:|---:|---:|")
            for m in [mm for mm in PLAN["derain"] if (task, mm) in by]:
                v = list(by[(task, m)].values())
                tot = sum(r["mse"] for r in v)
                L.append(f"| {m} | {100*np.mean([r['d1']['area_hi'] for r in v]):.1f}% | {100*sum(r['d1']['ER_hi'] for r in v)/tot:.1f}% | {100*(1-sum(r['d1']['ER_hi'] for r in v)/tot):.1f}% | {100*np.mean([r['d1']['area_lo'] for r in v]):.1f}% | {100*sum(r['d1']['ER_lo'] for r in v)/tot:.1f}% | {np.nanmedian([r['d1']['alpha_R_hi'] for r in v]):+.3f} |")
            L.append("\n| student | dB if matched teacher ON mask (>24) | OFF mask | ON mask (>8, dilated) | OFF |\n|---|---:|---:|---:|---:|")
            for m in [mm for mm in PLAN["derain"] if mm != "teacher" and (task, mm) in by]:
                S = by[(task, m)]
                def cfm(k, on):
                    o = []
                    for nm in T:
                        s, t = S[nm], T[nm]
                        es, et = s["d1"][k], t["d1"][k]
                        if not on:
                            es, et = s["mse"] - es, t["mse"] - et
                        o.append(10 * math.log10(s["mse"] / max(s["mse"] - es + et, 1e-12)))
                    return float(np.mean(o))
                L.append(f"| {m} | {cfm('ER_hi', True):+.3f} | {cfm('ER_hi', False):+.3f} | {cfm('ER_lo', True):+.3f} | {cfm('ER_lo', False):+.3f} |")
            for m in ("S21-DLW", "S22-DR1T"):
                if (task, m) in by:
                    S, B = by[(task, m)], by[(task, "S11-s0")]
                    L.append(f"\n**{m} vs S11-s0, where did its derain change land** (share of its error reduction, D2 raw):")
                    tot = sum(B[nm]["mse"] - S[nm]["mse"] for nm in B)
                    parts = []
                    for gname, idx in {"L1": [0, 1, 2], "L2": [3, 4, 5], "L3": [6, 7, 8], "L4": [9, 10, 11], "LL4": [12]}.items():
                        parts.append(f"{gname} {100*sum(sum(B[nm]['E'][i]-S[nm]['E'][i] for i in idx) for nm in B)/tot:.0f}%")
                    on = sum(B[nm]["d1"]["ER_hi"] - S[nm]["d1"]["ER_hi"] for nm in B) / tot
                    L.append("  " + ", ".join(parts) + f"; on rain mask {100*on:.0f}%, off mask {100*(1-on):.0f}%. "
                             f"PSNR {np.mean([r['psnr'] for r in S.values()]):.3f} vs {np.mean([r['psnr'] for r in B.values()]):.3f}.")
        for m in PAIRED:
            if (task, m) not in by or (task, "S11-s0") not in by:
                continue
            A, Bm = by[(task, "S11-s0")], by[(task, m)]
            common = [nm for nm in A if nm in Bm]
            dps = np.mean([10 * math.log10(A[nm]["mse"] / Bm[nm]["mse"]) for nm in common])
            L.append(f"\n### {m} vs S11-s0 (paired, both seed 0): where the difference lands\n")
            L.append(f"PSNR change {dps:+.3f} dB (positive = {m} better). Each cell: dB S11-s0 would gain "
                     f"if its error in that part were {m}'s (exact per part, not additive).\n")
            groups = {"L1": [0, 1, 2], "L2": [3, 4, 5], "L3": [6, 7, 8], "L4": [9, 10, 11], "LL4": [12],
                      "H": [0, 3, 6, 9], "V": [1, 4, 7, 10], "D": [2, 5, 8, 11]}
            for key, lab in [("E", "raw")] + ([("E_veil", "veil removed")] if task == "dehaze" else []):
                cells = []
                for gname, idx in groups.items():
                    v = np.mean([10 * math.log10(sum(A[nm][key]) / max(
                        sum(A[nm][key]) - sum(A[nm][key][i] for i in idx) + sum(Bm[nm][key][i] for i in idx), 1e-12))
                        for nm in common])
                    cells.append(f"{gname} {v:+.3f}")
                L.append(f"- {lab}: " + "; ".join(cells))
            if task == "dehaze":
                vA = np.mean([10 * math.log10(1 / A[nm]["mse_veil"]) for nm in common])
                vB = np.mean([10 * math.log10(1 / Bm[nm]["mse_veil"]) for nm in common])
                L.append(f"- veil-removed PSNR: {vB:.3f} vs {vA:.3f} ({vB - vA:+.3f})")
            if task == "derain":
                on = np.mean([10 * math.log10(A[nm]["mse"] / max(A[nm]["mse"] - A[nm]["d1"]["ER_lo"] + Bm[nm]["d1"]["ER_lo"], 1e-12)) for nm in common])
                off = np.mean([10 * math.log10(A[nm]["mse"] / max(A[nm]["d1"]["ER_lo"] + Bm[nm]["mse"] - Bm[nm]["d1"]["ER_lo"], 1e-12)) for nm in common])
                L.append(f"- rain region (>8/255, dilated): {on:+.3f} dB; rest of image: {off:+.3f} dB")
            L.append(f"- SSIM {np.mean([Bm[nm]['ssim_h'] for nm in common]):.4f} vs {np.mean([A[nm]['ssim_h'] for nm in common]):.4f}")
    (OUT / "diagnostics_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["derain", "denoise", "dehaze"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="+", default=None,
                    help="run only these models; rows already saved for the others are kept")
    ap.add_argument("--gpu-cap-gib", type=float, default=3.5,
                    help="hard per-process cap on a shared card; exceeding it OOMs this job only")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.device.startswith("cuda"):
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_cap_gib / total), 0)
    if not a.summarize:
        run(a.tasks, a.limit, a.device, a.models)
    summarize()
