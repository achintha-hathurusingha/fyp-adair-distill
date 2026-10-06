"""Read-only S48 forward/loss probe; prints JSON for the review."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.build import TASK_IDS, build_multitask_loader, resolve_task_sources
from src.losses.reconstruction import CharbonnierLoss
from src.losses.wavelet import wavelet_subband_loss
from src.models.feature_adapter import FeatureAdapter
from src.models.teacher_wrapper import load_teacher
from src.train.train import build_model
from src.utils.config import teacher_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630"
torch.set_num_threads(8)
device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 6 * 2**30 else "cpu"
ck = torch.load(RUN / "last.pth", map_location="cpu", weights_only=False)
cfg = ck["config"]
model = build_model(cfg).to(device).eval()
model.load_state_dict({**model.state_dict(), **ck["ema"]}, strict=True)
teacher = load_teacher(teacher_checkpoint("all_in_one"), device=device)
print(json.dumps({"device": device, "checkpoint_iteration": ck["iteration"], "checkpoint_keys": sorted(ck),
                  "adapter_saved": "adapter" in ck, "enc_adapters_saved": "enc_adapters" in ck}), flush=True)

def stats(t):
    t = t.detach().float()
    return {"shape": list(t.shape), "mean": float(t.mean()), "std": float(t.std(unbiased=False)),
            "min": float(t.min()), "max": float(t.max())}

def trace(net, x, names):
    rows, handles = [], []
    for name in names:
        mod = net.get_submodule(name)
        def hook(_m, inp, out, n=name):
            if isinstance(out, torch.Tensor):
                rows.append({"module": n, "input": stats(inp[0]), "output": stats(out)})
        handles.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        y = net(x)
    for h in handles: h.remove()
    return rows, stats(y)

student_names = ["intro"]
for i in range(4): student_names += [f"encoders.{i}", f"downs.{i}"]
student_names += ["middle_blks", "mid_strip"]
for i in range(4):
    student_names += [f"ups.{i}", f"decoders.{i}"]
    if i == 0: student_names += ["dec_strip"]
    if i in (2, 3): student_names += [f"streak_gates.{i}"]
student_names += ["ending"]
teacher_names = ["net.patch_embed", "net.encoder_level1", "net.down1_2", "net.encoder_level2",
                 "net.down2_3", "net.encoder_level3", "net.down3_4", "net.latent",
                 "net.fre1", "net.up4_3", "net.reduce_chan_level3", "net.decoder_level3",
                 "net.fre2", "net.up3_2", "net.reduce_chan_level2", "net.decoder_level2",
                 "net.fre3", "net.up2_1", "net.decoder_level1", "net.refinement", "net.output"]

im = np.asarray(Image.open(ROOT / "data/test/dehaze/sots_clean/input/0019_0.8_0.16.jpg").convert("RGB"))
if im.shape[:2] != (413, 550):
    im = np.asarray(Image.fromarray(im).resize((550, 413)))
sots = torch.from_numpy(im.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255

# The first real training micro-batch supplies the crop and loss magnitudes.
data = cfg["data"]
loader = build_multitask_loader(resolve_task_sources(data["tasks"], ROOT / "data"),
    batch_size=data["batch_size"], patch_size=data["patch_size"], sigmas=tuple(data["sigmas"]),
    num_workers=0, seed=0, length=data["batch_size"] * 2, cache_budget_gb=0.01)
degraded, clean, provenance = next(iter(loader))
print(json.dumps({"batch": {"shape": list(degraded.shape), "tasks": provenance["task"].tolist()}}), flush=True)
crop = degraded[:1].to(device)
for label, x in (("crop", crop), ("sots", sots)):
    rows, out = trace(model, x, student_names)
    padded = model._pad(x)
    ending = next(r["output"] for r in rows if r["module"] == "ending")
    residual = None
    cap = {}
    hh = model.ending.register_forward_hook(lambda m, a, o: cap.__setitem__("ending", o))
    with torch.no_grad(): model(x)
    hh.remove()
    residual = cap["ending"] + padded
    print(json.dumps({"trace": label, "input": stats(x), "pad": stats(padded),
                      "dcp": stats(__import__('src.models.theory_blocks', fromlist=['dark_channel_prior']).dark_channel_prior(padded)),
                      "student": rows, "student_residual": stats(residual), "student_final": out}), flush=True)
rows, out = trace(teacher, crop, teacher_names)
print(json.dumps({"trace": "teacher_crop", "input": stats(crop), "teacher": rows, "teacher_final": out}), flush=True)

# Reproduce the four active S48 terms with the saved encoder adapter weights.
degraded, clean = degraded.to(device), clean.to(device)
tids = provenance["task"].to(device)
enc_s, enc_t, mid = {}, {}, {}
hooks = []
for i in (0, 1):
    hooks.append(model.encoders[i].register_forward_hook(lambda m, a, o, i=i: enc_s.__setitem__(i, o)))
    hooks.append(getattr(teacher.net, f"encoder_level{i+1}").register_forward_hook(lambda m, a, o, i=i: enc_t.__setitem__(i, o)))
hooks.append(model.middle_blks.register_forward_hook(lambda m, a, o: mid.__setitem__("student", o)))
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        pred = model(degraded)
    with torch.autocast("cuda", enabled=False):
        soft, latent = teacher.forward_with_latent(degraded.float())
for h in hooks: h.remove()
criterion = CharbonnierLoss(1e-3)
gt = criterion(pred.float(), clean)
kd = criterion(pred.float(), soft.float())
rain = tids == TASK_IDS["derain"]
wav = wavelet_subband_loss(pred.float()[rain], clean.float()[rain], cfg["loss"]["wav_bands"],
                           degraded=degraded.float()[rain], mask_thresh=cfg["loss"]["wav_mask_thresh"])
adapter = FeatureAdapter(384, 384, 2).to(device)
adapted = adapter.match_target(mid["student"].float(), latent.float())
feat = (adapted - latent.float()).abs().mean()
ef_terms, pair_shapes = [], []
for i in (0, 1):
    key = f"enc{i}__encoder_level{i+1}"
    ad = FeatureAdapter(enc_s[i].shape[1], enc_t[i].shape[1], 1).to(device)
    ad.load_state_dict({k[len(key)+1:]: v for k, v in ck["enc_adapters"].items() if k.startswith(key + ".")})
    ao = ad.match_target(enc_s[i].float(), enc_t[i].float())
    ef_terms.append((ao - enc_t[i].float()).abs().mean())
    pair_shapes.append({"student": list(enc_s[i].shape), "teacher": list(enc_t[i].shape), "adapted": list(ao.shape)})
encfeat = sum(ef_terms) / 2
print(json.dumps({"loss": {"gt_raw": float(gt), "response_raw": float(kd),
    "feature_raw_random_adapter": float(feat), "encoder_raw": float(encfeat),
    "encoder_pair_raw": [float(v) for v in ef_terms], "wavelet_raw": float(wav),
    "weighted_gt": float(gt), "weighted_response": float(kd),
    "weighted_feature_random_adapter": float(feat * .01),
    "weighted_encoder": float(encfeat * .5), "weighted_wavelet": float(wav),
    "total_random_adapter": float(gt + kd + feat * .01 + encfeat * .5 + wav),
    "student_middle": list(mid["student"].shape), "teacher_latent": list(latent.shape),
    "adapted_middle": list(adapted.shape), "encoder_shapes": pair_shapes}}), flush=True)
