"""Is sequential (band-by-band) degradation removal worth building, and in what order?

Every frequency block in this project splits a feature map into B radial bands, gates them
all at once, and sums. The CASCADE proposal instead removes degradation one band at a time,
re-estimating what is left after each stage. Before building that, this script measures,
on the leak-free evaluation sets only, the two facts that decide whether the idea has a
basis at all:

  (a) how the degradation's own energy is distributed across bands (concentrated => staging
      is natural; spread => staging is arbitrary), and

  (b) whether band removal is SEPARABLE or ENTANGLED. The test is the oracle band-wise
      scalar-gain filter: the best gain g_b for each band alone, versus all bands' best
      gains applied together. If the individual MSE reductions sum to the joint reduction,
      the bands do not interact, and a cascade cannot buy anything a one-shot gated block
      could not -- staging would be pure overhead.

Then, conditional on that: the order greedy re-optimisation selects, the low-to-high vs
high-to-low comparison our error-spectrum measurement implies, and -- because a cascade of
linear filters is still one linear filter, capped by an oracle worth only +0.68 dB dehaze /
+0.87 dB derain -- the NONLINEAR headroom: how much a spatially varying (per-patch) oracle
band gain beats the single global gain per band. That difference is the only thing a
nonlinear cascade could actually target.

Read-only w.r.t. runs/ and data/. No model is loaded and no training is touched: this is a
property of the DATA, not of any checkpoint, which is why it can decide the design question
before a single arm is spent on it.

Evaluation sets (leak-free ONLY -- the `demo` roots are carved from training data and
inflate derain by +1.08 dB and dehaze by +4.57 dB, so they are never used here):
    denoise  data/test/denoise/bsd68        (clean images; Gaussian noise synthesised at
                                             eval with filename-derived seeds, sigma 15/25/50)
    derain   data/test/derain/rain100L      (input/ + target/)
    dehaze   data/test/dehaze/sots_clean    (input/ + target/)

Usage:
    python scripts/cascade_order_probe.py                  # full run, writes JSON + prints
    python scripts/cascade_order_probe.py --limit 20       # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from src.data.datasets import build_dataset  # noqa: E402
from src.eval.metrics import ADAIR_DEFAULT, psnr as adair_psnr  # noqa: E402

# --------------------------------------------------------------------------------------
# Band definition. Identical to scripts/error_spectrum.py so that the shares reported here
# are directly comparable to the student-minus-teacher MSE excess measured there
# (derain: 20.1 / 55.1 / 15.5 / 7.9 / 1.3 / 0.1 %, lowest band first).
# --------------------------------------------------------------------------------------
NB_DEFAULT = 6
_NYQ = 0.70710678  # max radius of fftfreq grid, sqrt(2)/2


def radial_bins(h: int, w: int, nb: int, device) -> torch.Tensor:
    """Radial band index per frequency, Nyquist-normalised, equal-width in radius."""
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    r = (fy ** 2 + fx ** 2).sqrt() / _NYQ
    return (r.clamp(0, 0.999) * nb).long()


def _to_hwc(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().transpose(1, 2, 0)


def psnr_of(pred: torch.Tensor, clean: torch.Tensor) -> float:
    """PSNR under the project's AdaIR convention (clip to [0,1], round to uint8, RGB)."""
    return adair_psnr(_to_hwc(pred), _to_hwc(clean), config=ADAIR_DEFAULT)


# --------------------------------------------------------------------------------------
# Per-image core measurement
# --------------------------------------------------------------------------------------
def band_components(x: torch.Tensor, idx: torch.Tensor, nb: int) -> torch.Tensor:
    """Split (3,H,W) into (nb,3,H,W) band components whose sum is exactly x."""
    X = torch.fft.fft2(x)
    out = torch.empty((nb,) + x.shape, dtype=x.dtype, device=x.device)
    for b in range(nb):
        out[b] = torch.fft.ifft2(X * (idx == b)).real
    return out


def analyse_image(x: torch.Tensor, y: torch.Tensor, nb: int,
                  patch_sizes: tuple[int, ...]) -> dict:
    """All per-image quantities. x = degraded, y = clean, both (3,H,W) float in [0,1].

    Everything in the linear (unclipped) domain is computed in closed form via Parseval;
    the reported PSNRs go through the project's real clip+round metric, so any deviation
    from exact separability that survives quantisation is measured, not assumed.
    """
    dev = x.device
    _, h, w = x.shape
    idx = radial_bins(h, w, nb, dev)

    X = torch.fft.fft2(x)
    Y = torch.fft.fft2(y)
    R = X - Y                                            # residual spectrum

    # --- (1) band-wise energy of the degradation residual -----------------------------
    rp = (R.real ** 2 + R.imag ** 2).sum(0)              # sum over RGB
    band_res = torch.stack([rp[idx == b].sum() for b in range(nb)])
    res_frac = (band_res / band_res.sum().clamp_min(1e-30)).cpu().numpy()

    # --- (2) oracle scalar gain per band ----------------------------------------------
    # Bands have disjoint frequency support, so by Parseval the squared error decomposes
    # EXACTLY as sum_b || g_b X_b - Y_b ||^2. Per band:
    #     A = sum|X|^2 , C = sum Re(X conj(Y)) , D = sum|Y|^2
    #     f(g) = g^2 A - 2 g C + D ,  g* = C/A ,  drop_b = f(1) - f(g*) = (A - C)^2 / A
    A = torch.stack([(X.real ** 2 + X.imag ** 2)[:, idx == b].sum() for b in range(nb)])
    C = torch.stack([(X.real * Y.real + X.imag * Y.imag)[:, idx == b].sum()
                     for b in range(nb)])
    D = torch.stack([(Y.real ** 2 + Y.imag ** 2)[:, idx == b].sum() for b in range(nb)])

    A = A.clamp_min(1e-30)
    g = (C / A)
    f1 = A - 2 * C + D                                   # per-band SSE at g_b = 1
    drop = (A - C) ** 2 / A                              # per-band SSE reduction at g_b*

    sse0 = float(f1.sum())
    drop_np = drop.cpu().numpy()
    # normaliser: SSE in Fourier -> per-pixel-per-channel MSE
    norm = 3.0 * h * w * h * w
    mse0 = sse0 / norm
    mse_ind = (sse0 - drop_np) / norm                     # only band b optimised
    mse_joint = (sse0 - drop_np.sum()) / norm

    # --- realistic (clipped, uint8-rounded) PSNRs -------------------------------------
    xb = band_components(x, idx, nb)                      # (nb,3,H,W), sums to x
    gv = g.view(nb, 1, 1, 1)
    rec_joint = (xb * gv).sum(0)
    psnr_deg = psnr_of(x, y)
    psnr_joint = psnr_of(rec_joint, y)
    psnr_ind = []
    for b in range(nb):
        rec_b = x + (g[b] - 1.0) * xb[b]                  # only band b re-gained
        psnr_ind.append(psnr_of(rec_b, y))
    psnr_ind = np.asarray(psnr_ind)

    # --- (3) greedy sequential: re-optimise the remaining bands on the residual --------
    # Implemented honestly: at every stage each not-yet-placed band's gain is re-derived
    # against the CURRENT reconstruction, not reused from the one-shot solve. max_regap
    # records how far a re-optimised gain ever drifts from the one-shot gain -- that drift
    # IS the entanglement, measured rather than assumed.
    remaining = list(range(nb))
    gains = torch.ones(nb, device=dev)
    greedy_order, greedy_psnr, greedy_mse = [], [psnr_deg], [mse0]
    max_regap = 0.0
    for _ in range(nb):
        best_b, best_drop, best_g = None, -1.0, None
        for b in remaining:
            # residual with band b removed from the current reconstruction
            cur = (xb * gains.view(nb, 1, 1, 1)).sum(0) - gains[b] * xb[b]
            Rb = torch.fft.fft2(y - cur)
            Xb = torch.fft.fft2(xb[b])
            m = idx == b
            a_ = (Xb.real ** 2 + Xb.imag ** 2)[:, m].sum().clamp_min(1e-30)
            c_ = (Xb.real * Rb.real + Xb.imag * Rb.imag)[:, m].sum()
            gb = c_ / a_
            d_ = float((c_ - gains[b] * a_) ** 2 / a_)    # SSE drop vs current gain
            max_regap = max(max_regap, abs(float(gb) - float(g[b])))
            if d_ > best_drop:
                best_b, best_drop, best_g = b, d_, gb
        gains[best_b] = best_g
        remaining.remove(best_b)
        greedy_order.append(best_b)
        rec = (xb * gains.view(nb, 1, 1, 1)).sum(0)
        greedy_psnr.append(psnr_of(rec, y))
        greedy_mse.append(float(((rec - y) ** 2).mean()))

    # --- (4) fixed orders: low-to-high vs high-to-low ---------------------------------
    fixed = {}
    for name, order in (("low_to_high", list(range(nb))),
                        ("high_to_low", list(range(nb))[::-1])):
        gg = torch.ones(nb, device=dev)
        seq = [psnr_deg]
        for b in order:
            gg[b] = g[b]
            seq.append(psnr_of((xb * gg.view(nb, 1, 1, 1)).sum(0), y))
        fixed[name] = seq

    # --- (5) nonlinear headroom: spatially varying (per-patch) oracle band gains -------
    patch = {}
    for p in patch_sizes:
        ph, pw = (h // p) * p, (w // p) * p
        if ph < p or pw < p:
            continue
        M = xb[:, :, :ph, :pw]
        T = y[:, :ph, :pw]
        nh, nw = ph // p, pw // p
        # (nb, npatch, N) with N = 3*p*p
        M = (M.reshape(nb, 3, nh, p, nw, p).permute(2, 4, 0, 1, 3, 5)
              .reshape(nh * nw, nb, 3 * p * p))
        T = (T.reshape(3, nh, p, nw, p).permute(1, 3, 0, 2, 4)
              .reshape(nh * nw, 3 * p * p))
        G = M @ M.transpose(1, 2)                                   # (npatch, nb, nb)
        r = (M * T.unsqueeze(1)).sum(-1)                            # (npatch, nb)
        ridge = 1e-8 * torch.diagonal(G, dim1=1, dim2=2).sum(-1, keepdim=True)
        G = G + (ridge.clamp_min(1e-20).unsqueeze(-1)
                 * torch.eye(nb, device=dev).unsqueeze(0))
        gp = torch.linalg.solve(G, r.unsqueeze(-1)).squeeze(-1)     # (npatch, nb)
        rec = (M * gp.unsqueeze(-1)).sum(1)                         # (npatch, N)
        rec = (rec.reshape(nh, nw, 3, p, p).permute(2, 0, 3, 1, 4).reshape(3, ph, pw))

        # CONTROL: one spatially varying scalar gain per patch with NO band split at all
        # (nb collapsed to 1). If this recovers most of what the per-band spatial oracle
        # recovers, then the headroom is spatial adaptivity, not band-wise processing --
        # and a band cascade is the wrong mechanism for it.
        M1 = M.sum(1)                                               # (npatch, N) == x
        a1 = (M1 * M1).sum(-1).clamp_min(1e-30)
        g1 = (M1 * T).sum(-1) / a1
        rec1 = (M1 * g1.unsqueeze(-1))
        rec1 = (rec1.reshape(nh, nw, 3, p, p).permute(2, 0, 3, 1, 4).reshape(3, ph, pw))

        patch[p] = {
            "psnr": psnr_of(rec, y[:, :ph, :pw]),
            "psnr_1band": psnr_of(rec1, y[:, :ph, :pw]),
            "psnr_global_ref": psnr_of(rec_joint[:, :ph, :pw], y[:, :ph, :pw]),
            "psnr_deg_ref": psnr_of(x[:, :ph, :pw], y[:, :ph, :pw]),
            "dof": nb * nh * nw,
            "dof_1band": nh * nw,
        }

    return {
        "res_frac": res_frac.tolist(),
        "gains": g.cpu().numpy().tolist(),
        "mse0": mse0,
        "mse_ind": mse_ind.tolist(),
        "mse_joint": mse_joint,
        "mse_drop_band": (drop_np / norm).tolist(),
        "psnr_deg": psnr_deg,
        "psnr_ind": psnr_ind.tolist(),
        "psnr_joint": psnr_joint,
        "greedy_order": greedy_order,
        "greedy_psnr": greedy_psnr,
        "greedy_mse": greedy_mse,
        "max_reopt_gain_drift": max_regap,
        "fixed": fixed,
        "patch": {str(k): v for k, v in patch.items()},
        "hw": [h, w],
    }


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def spread(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "p05": float(np.percentile(a, 5)), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()),
            "max": float(a.max()), "n": int(a.size)}


def fmt(s: dict, w: int = 0) -> str:
    return f"{s['mean']:{w}.4f} +/-{s['sd']:.4f}"


def aggregate(recs: list[dict], nb: int, patch_sizes) -> dict:
    n = len(recs)
    res = np.array([r["res_frac"] for r in recs])
    gains = np.array([r["gains"] for r in recs])
    mse0 = np.array([r["mse0"] for r in recs])
    mse_joint = np.array([r["mse_joint"] for r in recs])
    drop_band = np.array([r["mse_drop_band"] for r in recs])
    psnr_deg = np.array([r["psnr_deg"] for r in recs])
    psnr_ind = np.array([r["psnr_ind"] for r in recs])
    psnr_joint = np.array([r["psnr_joint"] for r in recs])

    # separability in the MSE domain -- the quantity that actually defines it
    sum_drop = drop_band.sum(1)
    joint_drop = mse0 - mse_joint
    ratio_mse = joint_drop / np.maximum(sum_drop, 1e-30)

    # separability as PSNR gains (superadditive purely because dB is a log of MSE)
    gi = psnr_ind - psnr_deg[:, None]
    gj = psnr_joint - psnr_deg
    ratio_psnr = gj / np.maximum(gi.sum(1), 1e-9)

    # analytic dB predicted by treating band drops as independent (log-additivity check)
    pred_sum_db = np.log10(mse0[:, None] / np.maximum(mse0[:, None] - drop_band, 1e-30))
    pred_sum_db = 10.0 * pred_sum_db.sum(1)
    pred_joint_db = 10.0 * np.log10(mse0 / np.maximum(mse_joint, 1e-30))

    order_counts = [{} for _ in range(nb)]
    for r in recs:
        for stage, b in enumerate(r["greedy_order"]):
            order_counts[stage][b] = order_counts[stage].get(b, 0) + 1
    greedy_psnr = np.array([r["greedy_psnr"] for r in recs])
    first_pick = np.array([r["greedy_order"][0] for r in recs])

    out = {
        "n_images": n,
        "res_frac": [spread(res[:, b]) for b in range(nb)],
        "oracle_gain": [spread(gains[:, b]) for b in range(nb)],
        "psnr_degraded": spread(psnr_deg),
        "psnr_gain_individual": [spread(gi[:, b]) for b in range(nb)],
        "psnr_gain_individual_sum": spread(gi.sum(1)),
        "psnr_gain_joint": spread(gj),
        "ratio_psnr_joint_over_sum": spread(ratio_psnr),
        "mse_drop_sum": spread(sum_drop),
        "mse_drop_joint": spread(joint_drop),
        "ratio_mse_joint_over_sum": spread(ratio_mse),
        "db_if_independent": spread(pred_sum_db),
        "db_joint_analytic": spread(pred_joint_db),
        "max_reopt_gain_drift": spread([r["max_reopt_gain_drift"] for r in recs]),
        "greedy_stage_choice_counts": [
            {str(k): v for k, v in sorted(d.items(), key=lambda kv: -kv[1])}
            for d in order_counts],
        "greedy_first_pick_mode": int(np.bincount(first_pick, minlength=nb).argmax()),
        "greedy_first_pick_hist": np.bincount(first_pick, minlength=nb).tolist(),
        "frac_images_greedy_is_low_to_high": float(np.mean(
            [r["greedy_order"] == list(range(nb)) for r in recs])),
        "frac_images_greedy_is_high_to_low": float(np.mean(
            [r["greedy_order"] == list(range(nb))[::-1] for r in recs])),
        "greedy_cum_psnr": [spread(greedy_psnr[:, k]) for k in range(nb + 1)],
        "fixed_cum_psnr": {
            name: [spread([r["fixed"][name][k] for r in recs]) for k in range(nb + 1)]
            for name in ("low_to_high", "high_to_low")},
        "patch_oracle": {},
    }
    for p in patch_sizes:
        sub = [r["patch"][str(p)] for r in recs if str(p) in r["patch"]]
        if not sub:
            continue
        out["patch_oracle"][str(p)] = {
            "n_images": len(sub),
            "psnr": spread([s["psnr"] for s in sub]),
            "gain_over_degraded": spread([s["psnr"] - s["psnr_deg_ref"] for s in sub]),
            "gain_over_global_bandgain": spread(
                [s["psnr"] - s["psnr_global_ref"] for s in sub]),
            "spatial_1band_gain_over_degraded": spread(
                [s["psnr_1band"] - s["psnr_deg_ref"] for s in sub]),
            "bands_add_over_spatial_1band": spread(
                [s["psnr"] - s["psnr_1band"] for s in sub]),
            "mean_dof_per_image": float(np.mean([s["dof"] for s in sub])),
            "mean_dof_per_image_1band": float(np.mean([s["dof_1band"] for s in sub])),
        }
    return out


# --------------------------------------------------------------------------------------
def iter_task(task: str, data_root: Path, sigma: int | None, limit: int | None):
    if task == "denoise":
        ds = build_dataset("denoise", data_root / "test/denoise/bsd68", sigma=sigma,
                           seed_mode="filename")
    elif task == "derain":
        ds = build_dataset("derain", data_root / "test/derain/rain100L")
    elif task == "dehaze":
        ds = build_dataset("dehaze", data_root / "test/dehaze/sots_clean")
    else:
        raise ValueError(task)
    for i, item in enumerate(ds):
        if limit is not None and i >= limit:
            break
        yield item


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bands", type=int, default=NB_DEFAULT)
    ap.add_argument("--patch-sizes", type=int, nargs="+", default=[64, 32, 16])
    ap.add_argument("--limit", type=int, default=None,
                    help="cap images per task/sigma (smoke test only)")
    ap.add_argument("--sigmas", type=int, nargs="+", default=[15, 25, 50])
    ap.add_argument("--tasks", nargs="+",
                    default=["denoise", "derain", "dehaze"])
    ap.add_argument("--device", default="cpu",
                    help="cpu keeps the GPU free for the training arms")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="cvpr2027/evidence/cascade_order.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    nb = args.bands
    dev = torch.device(args.device)
    ps = tuple(args.patch_sizes)

    paths = yaml.safe_load(open("configs/paths.local.yaml"))
    data_root = Path(paths["data_root"])

    jobs = []
    for t in args.tasks:
        if t == "denoise":
            jobs += [(f"denoise_s{s}", "denoise", s) for s in args.sigmas]
        else:
            jobs.append((t, t, None))

    results = {"meta": {"bands": nb, "patch_sizes": list(ps), "device": args.device,
                        "sigmas": args.sigmas, "limit": args.limit,
                        "band_edges_nyquist_normalised":
                            [round(i / nb, 4) for i in range(nb + 1)],
                        "eval_roots": {
                            "denoise": "data/test/denoise/bsd68 (noise synthesised, "
                                       "filename-seeded)",
                            "derain": "data/test/derain/rain100L",
                            "dehaze": "data/test/dehaze/sots_clean"},
                        "metric": "AdaIR default PSNR: clip [0,1], round to uint8, RGB, "
                                  "no border crop"}}

    for label, task, sigma in jobs:
        recs = []
        for name, xdeg, xcln in iter_task(task, data_root, sigma, args.limit):
            recs.append(analyse_image(xdeg.to(dev), xcln.to(dev), nb, ps))
            if len(recs) % 25 == 0:
                print(f"  {label}: {len(recs)} images", flush=True)
        results[label] = aggregate(recs, nb, ps)
        print(f"[done] {label}: {len(recs)} images", flush=True)

    if "denoise" in args.tasks and len(args.sigmas) > 1:
        # denoise headline = mean over sigmas, as everywhere else in this project
        keys = [f"denoise_s{s}" for s in args.sigmas]
        results["denoise_mean_over_sigma"] = {
            "note": "unweighted mean of the per-sigma means; spreads are NOT pooled",
            "psnr_gain_joint": float(np.mean(
                [results[k]["psnr_gain_joint"]["mean"] for k in keys])),
            "psnr_gain_individual_sum": float(np.mean(
                [results[k]["psnr_gain_individual_sum"]["mean"] for k in keys])),
            "ratio_mse_joint_over_sum": float(np.mean(
                [results[k]["ratio_mse_joint_over_sum"]["mean"] for k in keys])),
        }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {outp}")
    report(results, nb, ps)


def report(res: dict, nb: int, ps) -> None:
    tasks = [k for k in res if k not in ("meta", "denoise_mean_over_sigma")]
    bl = "  ".join(f"b{b}" for b in range(nb))

    print("\n" + "=" * 92)
    print("1. RESIDUAL ENERGY BY BAND  (fraction of ||degraded - clean||^2, mean +/- sd)")
    print("   b0 = lowest radial frequency ... b%d = highest, Nyquist-normalised" % (nb - 1))
    print("=" * 92)
    for t in tasks:
        r = res[t]
        print(f"  {t:<12} n={r['n_images']:<4} " +
              "  ".join(f"{s['mean']*100:5.1f}+/-{s['sd']*100:4.1f}"
                        for s in r["res_frac"]))

    print("\n" + "=" * 92)
    print("2. SEPARABLE OR ENTANGLED?  oracle scalar gain per band, alone vs together")
    print("=" * 92)
    print(f"  {'task':<12} {'sum(indiv dB)':>14} {'joint dB':>10} {'ratio':>8}"
          f" {'MSE-drop ratio':>16} {'max reopt dg':>13}")
    for t in tasks:
        r = res[t]
        print(f"  {t:<12} {fmt(r['psnr_gain_individual_sum']):>22}"
              f" {r['psnr_gain_joint']['mean']:9.4f}"
              f" {r['ratio_psnr_joint_over_sum']['mean']:8.4f}"
              f" {r['ratio_mse_joint_over_sum']['mean']:11.6f}"
              f" +/-{r['ratio_mse_joint_over_sum']['sd']:.1e}"
              f" {r['max_reopt_gain_drift']['max']:13.2e}")
    print("  MSE-drop ratio == 1.000 means the bands do NOT interact: the individual")
    print("  MSE reductions sum exactly to the joint one. Any PSNR ratio > 1 is then the")
    print("  logarithm, not entanglement.")
    print(f"\n  per-band individual PSNR gain (dB):   {bl}")
    for t in tasks:
        print(f"  {t:<12} " + "  ".join(f"{s['mean']:6.3f}"
                                        for s in res[t]["psnr_gain_individual"]))

    print("\n" + "=" * 92)
    print("3. GREEDY ORDER  (re-optimise the remaining bands on the residual each stage)")
    print("=" * 92)
    for t in tasks:
        r = res[t]
        picks = " -> ".join(next(iter(d)) if d else "?"
                            for d in r["greedy_stage_choice_counts"])
        print(f"  {t:<12} modal order  b{picks}")
        print(f"  {'':<12} stage-1 agreement across images: " +
              ", ".join(f"b{k}:{v}" for k, v in
                        list(r['greedy_stage_choice_counts'][0].items())[:3]))
        print(f"  {'':<12} cum PSNR " +
              "  ".join(f"{s['mean']:.3f}" for s in r["greedy_cum_psnr"]))

    print("\n" + "=" * 92)
    print("4. LOW-TO-HIGH vs HIGH-TO-LOW  (cumulative PSNR after k stages, dB)")
    print("=" * 92)
    for t in tasks:
        r = res[t]
        print(f"  {t}")
        for name in ("low_to_high", "high_to_low", "greedy"):
            seq = (r["greedy_cum_psnr"] if name == "greedy"
                   else r["fixed_cum_psnr"][name])
            print(f"    {name:<12} " + "  ".join(f"{s['mean']:7.4f}" for s in seq))

    print("\n" + "=" * 92)
    print("5. NONLINEAR HEADROOM  (per-patch oracle band gains vs one global gain/band)")
    print("=" * 92)
    print(f"  {'task':<12} {'patch':>6} {'gain vs degraded':>22}"
          f" {'over global bands':>22} {'1-band spatial':>22}"
          f" {'bands add':>20} {'dof/img':>8}")
    for t in tasks:
        for p in ps:
            d = res[t]["patch_oracle"].get(str(p))
            if not d:
                continue
            print(f"  {t:<12} {p:>6} {fmt(d['gain_over_degraded']):>22}"
                  f" {fmt(d['gain_over_global_bandgain']):>22}"
                  f" {fmt(d['spatial_1band_gain_over_degraded']):>22}"
                  f" {fmt(d['bands_add_over_spatial_1band']):>20}"
                  f" {d['mean_dof_per_image']:8.0f}")
    print("  '1-band spatial' = one spatially varying scalar gain per patch, NO band split")
    print("  (dof/img divided by %d). 'bands add' = what the band decomposition buys on"
          % nb)
    print("  top of pure spatial adaptivity at the same patch size.")
    print()

    print("=" * 92)
    print("GREEDY ORDER AGREEMENT")
    print("=" * 92)
    for t in tasks:
        r = res[t]
        print(f"  {t:<12} first pick hist {r['greedy_first_pick_hist']}"
              f"   exactly low->high in {r['frac_images_greedy_is_low_to_high']*100:.1f}%"
              f" of images, high->low in"
              f" {r['frac_images_greedy_is_high_to_low']*100:.1f}%")
    print()


if __name__ == "__main__":
    main()
