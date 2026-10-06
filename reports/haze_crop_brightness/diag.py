"""Why do crops hurt dehazing, and why are unseen-scene outputs too dark?

Inference only on the final 90k EMA checkpoints of S11 and S48. Nothing is
trained or modified. Three experiments on the 500 SOTS-outdoor images
(424 leak-free validation + 76 pixel-identical copies of OTS training images):

A. Crop mechanism. The scored region is a 16-aligned central 128x128 patch.
   Inputs: full image; 256 crop (64 px of true context on every side);
   128 crop (no context); 128 crop reflect-padded to 256 (no new content,
   but the scored pixels are away from the boundary). Then "transplants":
   the crop is run while every whole-image average inside the network
   (the 38 AdaptiveAvgPool2d channel means and the 2 strip-pooling gates)
   is replaced by the value the same network computed on the full image.
   If a transplant recovers the full-image score, the crop effect travels
   through those global statistics, not through local convolution context.
   The reverse transplant (full image run with the 128-crop's channel means)
   checks the same thing from the other side.

B. Scene familiarity. The same synthetic homogeneous haze
   I = J*t + A*(1-t) is applied to clean SOTS targets of 75 scenes that are in
   OTS training and 417 scenes that are not. Same haze, same generator, only
   familiarity differs.

C. Brightness equivariance. The hazy input is scaled by k=0.8. Physically
   that is the same scene with clean k*J and airlight k*A, so an unbiased
   model should return k times its normal output.

Output: one JSON line per image/model in results.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.data.datasets import load_rgb_uint8, to_tensor  # noqa: E402
from src.models.theory_blocks import StripPoolingGate  # noqa: E402
from src.train.train import build_model  # noqa: E402

CKPTS = {
    "S11": REPO / "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
    "S48": REPO / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth",
    "S41": REPO / "runs/1p5b/S41-KD-DEHAZESPEC/S41-KD-DEHAZESPEC_seed0_20260926_220357/last.pth",
    # 30k continuations of S48 (Nuwan/fyp-s53 snapshot runs)
    "S54": Path("/home/minura/FYP/Workspace/Nuwan/fyp-s53/runs/1p5b/S54-SPEC-P256-CONT/"
                "S54-SPEC-P256-CONT_seed0_20261005_120647/last.pth"),
    "S53": Path("/home/minura/FYP/Workspace/Nuwan/fyp-s53/runs/1p5b/S53-P256-CONT/"
                "S53-P256-CONT_seed0_20261005_115246/last.pth"),
}
CKPTS["S56"] = Path("/home/minura/FYP/Workspace/Nuwan/fyp-s56-results/last.pth")  # copied from elgin
FINAL_ITERS = {"S11": 90_000, "S48": 90_000, "S41": 90_000, "S54": 30_000, "S53": 30_000,
               "S56": 30_000}
SOTS = REPO / "data/dehaze/RESIDE/SOTS/outdoor"
VAL = REPO / "data/test/dehaze/sots_clean/input"
HAZE_SETTINGS = ((0.5, 0.9), (0.7, 0.8), (0.6, 1.0))   # (t, A) for experiment B
K_SCALE = 0.8                                          # experiment C


def load_model(path: Path, device: torch.device) -> nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(state["config"])
    ema = state["ema"]
    if "shadow" in ema:
        ema = ema["shadow"]
    model.load_state_dict({**state["model"], **ema}, strict=True)
    final = next((v for k, v in FINAL_ITERS.items() if CKPTS.get(k) == path), None)
    assert final is None or int(state["iteration"]) == final, (path, state["iteration"])
    return model.eval().to(device)


class StatsTap:
    """Record / replay every whole-image average inside the network.

    Channel means: forward hooks on nn.AdaptiveAvgPool2d (SCA in every NAFBlock
    plus the streak gates). Strip means: StripPoolingGate.forward is wrapped so
    its row/column means can be replaced by the full-image ones, sliced to the
    crop's rows/columns at that stage's resolution (offsets are 16-aligned, so
    the crop's feature grid coincides with the full image's at every scale).
    """

    def __init__(self, model: nn.Module) -> None:
        self.mode = "off"            # off | record | replay
        self.replay_pool = False
        self.replay_strip = False
        self.pool_store: list[torch.Tensor] = []
        self.strip_store: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.full_hw = (0, 0)
        self.offset = (0, 0)
        self._pi = 0
        self._si = 0
        for m in model.modules():
            if isinstance(m, nn.AdaptiveAvgPool2d):
                m.register_forward_hook(self._pool_hook)
            if isinstance(m, StripPoolingGate):
                m.forward = types.MethodType(self._strip_forward_factory(), m)

    def begin(self, mode: str, *, pool: bool = False, strip: bool = False,
              offset: tuple[int, int] = (0, 0)) -> None:
        self.mode, self.replay_pool, self.replay_strip = mode, pool, strip
        self.offset = offset
        self._pi = self._si = 0
        if mode == "record":
            self.pool_store, self.strip_store = [], []

    def end(self) -> None:
        if self.mode == "replay":
            assert self._pi == len(self.pool_store), (self._pi, len(self.pool_store))
            assert self._si == len(self.strip_store), (self._si, len(self.strip_store))
        self.mode = "off"

    def _pool_hook(self, module, inputs, output):
        if self.mode == "record":
            self.pool_store.append(output.detach().clone())
        elif self.mode == "replay":
            stored = self.pool_store[self._pi]
            self._pi += 1
            if self.replay_pool:
                return stored
        return None

    def _strip_forward_factory(self):
        tap = self

        def forward(gate, x):
            y = gate.reduce(x)
            mh = y.mean(dim=3, keepdim=True)
            mw = y.mean(dim=2, keepdim=True)
            if tap.mode == "record":
                tap.strip_store.append((mh.detach().clone(), mw.detach().clone()))
            elif tap.mode == "replay":
                fh, fw = tap.strip_store[tap._si]
                tap._si += 1
                if tap.replay_strip:
                    scale = tap.full_hw[0] // fh.shape[2]
                    assert tap.full_hw[1] // fw.shape[3] == scale
                    oy, ox = tap.offset[0] // scale, tap.offset[1] // scale
                    h, w = x.shape[-2:]
                    mh = fh[:, :, oy:oy + h, :]
                    mw = fw[:, :, :, ox:ox + w]
            return x + gate.fuse(gate.conv_h(mh) + gate.conv_w(mw))

        return forward


def measures(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    p = pred.clamp(0, 1).double()
    g = target.clamp(0, 1).double()
    err = p - g
    mse = float((err * err).mean())
    bias = float(err.mean())
    mse_debiased = mse - bias * bias          # oracle: remove the mean error
    return {
        "psnr": -10 * math.log10(mse) if mse > 0 else float("inf"),
        "dark": -255.0 * bias,                # >0: prediction darker than target
        "psnr_debiased": -10 * math.log10(mse_debiased) if mse_debiased > 0 else float("inf"),
    }


def affine_fit(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Least-squares y ~ a*x + b on gray intensities (global, one per image)."""
    xg = x.mean(dim=1).flatten().double()
    yg = y.mean(dim=1).flatten().double()
    xm, ym = xg.mean(), yg.mean()
    var = ((xg - xm) ** 2).mean()
    a = float(((xg - xm) * (yg - ym)).mean() / var) if var > 0 else float("nan")
    return a, float(ym - a * xm)


def aligned_region(h: int, w: int, size: int = 128, margin: int = 64) -> tuple[int, int]:
    def one(n: int) -> int:
        o = int(round((n - size) / 2 / 16)) * 16
        return max(margin, min(o, n - size - margin))
    y, x = one(h), one(w)
    assert y % 16 == 0 and x % 16 == 0
    return y, x


@torch.no_grad()
def run_image(model, tap, inp, tgt, device) -> dict:
    x = inp.unsqueeze(0).to(device)
    g = tgt.unsqueeze(0).to(device)
    _, _, H, W = x.shape
    y0, x0 = aligned_region(H, W)
    sl = (slice(None), slice(None), slice(y0, y0 + 128), slice(x0, x0 + 128))
    g128 = g[sl]
    out: dict = {"h": H, "w": W, "y0": y0, "x0": x0}

    # full image, recording every global statistic
    tap.full_hw = (H, W)
    tap.begin("record")
    pred_full = model(x)
    tap.end()
    full_pool, full_strip = tap.pool_store, tap.strip_store
    out["full_frame"] = measures(pred_full, g)
    out["full"] = measures(pred_full[sl], g128)
    a, b = affine_fit(x, pred_full)
    a_t, b_t = affine_fit(x, g)
    out["affine"] = {"a_pred": a, "b_pred": b, "a_tgt": a_t, "b_tgt": b_t}
    out["input_mean_full"] = float(x.mean()) * 255
    out["input_mean_128"] = float(x[sl].mean()) * 255

    def crop(t, oy, ox, size):
        return t[:, :, oy:oy + size, ox:ox + size]

    # 256 crop: native, then with full-image statistics
    c256 = crop(x, y0 - 64, x0 - 64, 256)
    out["c256"] = measures(model(c256)[:, :, 64:192, 64:192], g128)
    tap.pool_store, tap.strip_store = full_pool, full_strip
    tap.begin("replay", pool=True, strip=True, offset=(y0 - 64, x0 - 64))
    out["c256_T"] = measures(model(c256)[:, :, 64:192, 64:192], g128)
    tap.end()

    # 128 crop: native (recording its own channel means for the reverse test)
    c128 = crop(x, y0, x0, 128)
    tap.begin("record")
    out["c128"] = measures(model(c128), g128)
    tap.end()
    c128_pool = tap.pool_store

    for name, pool, strip in (("c128_T", True, True), ("c128_Tpool", True, False),
                              ("c128_Tstrip", False, True)):
        tap.pool_store, tap.strip_store = full_pool, full_strip
        tap.begin("replay", pool=pool, strip=strip, offset=(y0, x0))
        out[name] = measures(model(c128), g128)
        tap.end()

    # 128 crop reflect-padded to 256: no new content, scored pixels off the edge
    refl = F.pad(c128, (64, 64, 64, 64), mode="reflect")
    out["c128_reflect"] = measures(model(refl)[:, :, 64:192, 64:192], g128)

    # reverse: full image run with the 128 crop's channel means
    tap.pool_store, tap.strip_store = c128_pool, full_strip
    tap.full_hw = (H, W)
    tap.begin("replay", pool=True, strip=False)
    pred_rev = model(x)
    tap.end()
    out["full_Tc128pool"] = measures(pred_rev[sl], g128)

    # C: brightness equivariance on the full image
    pred_k = model(x * K_SCALE)
    out["k08_full_frame"] = measures(pred_k, g * K_SCALE)
    out["k08_ratio_of_means"] = float(pred_k.mean() / pred_full.mean())
    return out


@torch.no_grad()
def run_homogeneous(model, clean, device) -> dict:
    j = clean.unsqueeze(0).to(device)
    res = {}
    for t, a in HAZE_SETTINGS:
        hazy = (j * t + a * (1 - t)).mul(255).round().div(255)
        res[f"t{t}_A{a}"] = measures(model(hazy), j)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("results.jsonl"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--memory-fraction", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--models", default="S11,S48", help="comma-separated keys of CKPTS")
    a = p.parse_args()

    torch.set_num_threads(2)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction, device=device)

    val = {q.stem for q in VAL.glob("*.jpg")}
    names = sorted(q.stem for q in (SOTS / "input").glob("*.jpg"))
    assert len(val) == 424 and len(names) == 500 and val <= set(names)
    if a.limit:
        names = names[:a.limit]

    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["model"], r["name"]))

    models = {k: load_model(CKPTS[k], device) for k in a.models.split(",")}
    taps = {k: StatsTap(m) for k, m in models.items()}

    with a.out.open("a") as fh:
        for i, name in enumerate(names):
            scene = name.split("_")[0]
            inp = to_tensor(load_rgb_uint8(SOTS / "input" / f"{name}.jpg"))
            tgt = to_tensor(load_rgb_uint8(SOTS / "target" / f"{scene}.png"))
            assert inp.shape == tgt.shape, (name, inp.shape, tgt.shape)
            group = "val424" if name in val else "copy76"
            for mk, model in models.items():
                if ("sots", mk, name) in done:
                    continue
                r = run_image(model, taps[mk], inp, tgt, device)
                fh.write(json.dumps({"kind": "sots", "model": mk, "name": name,
                                     "scene": scene, "group": group, **r}) + "\n")
            fh.flush()
            if (i + 1) % 50 == 0:
                print(f"sots {i + 1}/{len(names)}", flush=True)

        # B: homogeneous haze on clean targets, seen vs unseen scenes
        seen = sorted({n.split("_")[0] for n in names if n not in val})
        unseen = sorted({n.split("_")[0] for n in names if n in val})
        for j, (group, scene) in enumerate([("seen", s) for s in seen] +
                                           [("unseen", s) for s in unseen]):
            clean = to_tensor(load_rgb_uint8(SOTS / "target" / f"{scene}.png"))
            for mk, model in models.items():
                if ("homog", mk, scene) in done:
                    continue
                r = run_homogeneous(model, clean, device)
                fh.write(json.dumps({"kind": "homog", "model": mk, "name": scene,
                                     "group": group, **r}) + "\n")
            fh.flush()
            if (j + 1) % 100 == 0:
                print(f"homog {j + 1}/{len(seen) + len(unseen)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    random.seed(0)
    main()
