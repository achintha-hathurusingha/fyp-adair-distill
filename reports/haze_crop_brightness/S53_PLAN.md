# S53-P256-CONT: does training on 256 crops fix the haze estimate?

Status: **running** since 2026-10-05 11:52 on devon (RTX 4090, fp32), PID 126278.
Code snapshot: `/home/minura/FYP/Workspace/Nuwan/fyp-s53` (see its `SNAPSHOT.md`;
config `configs/train/s53_p256_cont.yaml`, arm `S53-P256-CONT`). Run directory:
`fyp-s53/runs/1p5b/S53-P256-CONT/S53-P256-CONT_seed0_20261005_115246/`.
Smoke test: starts from S48 exactly (validation 32.796 at step 20 vs S48's 32.793),
all three KD terms active, peak 7.0 GB.

## Question

`README.md` showed that the network's haze/airlight estimate lives in its 40
whole-image averages, and those were only ever trained on 128x128 crops. The NPU
runs at 256x256. Does training on 256 crops, at the same compute, give a better
haze estimate, especially at the 256 input the device uses?

## Design: one change against an existing control

| | S52-CTRL-CONT (control, already running on Aberdeen) | S53-P256-CONT (new, devon) |
|---|---|---|
| start | S48-ENCKD final 90k EMA weights | same |
| steps | 30k, lr 2e-4, warmup 500, cosine to 1e-6 | same |
| loss | S48's full loss: GT + AdaIR response KD + bottleneck KD + encoder KD + rain wavelet loss | same |
| teacher | AdaIR all-in-one `adair3d.ckpt` | same |
| precision | fp32 | fp32 (to match) |
| **crop** | **128x128** | **256x256** |
| **crops per step** | **32** (4 x accum 8) | **8** (4 x accum 2) |
| pixels per step | 524,288 | 524,288 (same compute) |

Same pixels per step, so S53 gets no extra training compute (Restormer's
progressive training also shrinks the batch as the patch grows). Inference
graph is unchanged (S11 architecture, 13.7 ms all-NPU), so no new device profile
is needed.

Run from a snapshot copy of the current code under `Nuwan/fyp-s53` (the way
S52 was set up), so Achintha's working tree is untouched.

## What we measure (both arms, final 30k checkpoints)

1. **Haze at 256 input** on the 424 unseen SOTS scenes: the device number. *Primary.*
2. Haze on full images (the usual SOTS score).
3. Darkness (mean darker-than-target) and the crop sensitivity from `diag.py`
   (256 vs full, 128 vs full).
4. The two other haze causes, as checks: x0.8 brightness scaling and the
   seen/unseen gap under identical haze.
5. Guards: BSD68 sigma 15/25/50 and Rain100L; O-HAZE and NH-HAZE reported.

## Expectations

- **Haze at 256 input: +0.2 to +0.5 dB.** The current 256-input penalty on unseen
  scenes is ~0.5 dB (S48) and 97% of it comes from the averages. Training them on
  256 regions is the most direct fix for exactly this.
- **Full-image haze: about +0.1 to +0.3 dB, possibly neutral.** More context
  should help the airlight estimate, but full SOTS images (~400x544) are still
  bigger than 256.
- **Darkness: somewhat lower** on unseen scenes (from +6.4/255 toward ~+4-5).
- **Not expected to change:** the x0.8 scaling ratio (~0.75) and the seen/unseen
  gap. Those come from the narrow training airlight and the 2,061 scenes, which
  S53 does not touch (that is fix 1 and fix 3). If S53 lowers darkness but these
  stay put, that confirms the causes are separate.
- **Rain/noise: roughly neutral.** Risk: with 8 crops per step, rain gets ~3 crops
  per step instead of ~11, so its gradient is noisier; S47/S48's rain gain could
  slip slightly.

## Pre-registered read (S53 vs S52-CTRL-CONT at 30k, paired per image)

- **Adopt 256** if haze at 256 input is >= +0.15 dB with a positive scene-bootstrap
  interval, full-image haze is no worse than -0.05 dB, rain drops <= 0.10 dB and
  denoise <= 0.03 dB.
- **Haze up but rain down:** follow up with haze-only 256 crops (needs a loader change).
- **Within +/-0.15 dB:** re-run the 128 control on devon before concluding (the
  current control is on a different GPU).
- **No change:** context is not the binding limit; prioritise fix 1 (brightness
  augmentation) and fix 3 (more scenes).

If adopted, the same 30k step applies to any finished 90k model, including the
DCPT student, to give DCPT + 256.

## Cost

Same compute per step as the control. About 15-20 h alone on devon in fp32, or
about 1-1.5 days if it shares the GPU with DCPT's 90k fine-tune.
