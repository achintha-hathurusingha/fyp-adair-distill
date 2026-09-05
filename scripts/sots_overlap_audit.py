"""Does the RESIDE SOTS-outdoor train/test overlap inflate OTHER methods too?

Established for AdaIR (scripts/sots_full_vs_clean.py): 76 of SOTS-outdoor images (75 scenes, one contributing two renders) of 492
clear scenes are also in the OTS training set, verified by content NCC, and the
released AdaIR checkpoint scores FULL 31.0626 / DISJOINT 30.0719 / OVERLAP
36.5901. The paper reports 31.06 -- i.e. the published number is the inflated one.

This script asks the same question of other released all-in-one checkpoints.
One harness (src.eval.evaluate + ADAIR_DEFAULT), one dataset loader, one
overlap definition, so the three numbers per method are comparable to each other
and to AdaIR's. Each method's architecture comes from its OWN vendored repo and
its OWN released weights -- nothing is patched to make it load.

Run one method at a time; results are merged into reports/sots_overlap_audit.json.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")

import torch

from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.data.datasets import build_dataset

FULL = "data/dehaze/RESIDE/SOTS/outdoor"
TRAIN_CLEAR = "data/Train/Dehaze/clear"
OUT = "reports/sots_overlap_audit.json"
TP = "third_party"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Published SOTS-outdoor PSNR as printed in each paper's 3-degradation table.
PUBLISHED = {
    # SOTS-outdoor PSNR as printed in each paper's 3-degradation table. Every
    # value was read off the paper, not recalled: AdaIR 31.06 (arXiv 2403.14614,
    # and our own established reproduction); PromptIR 30.58 and AirNet 27.94
    # (quoted identically by HOGformer Tab.3, MoCE-IR Tab.1 and DFPIR Tab.1);
    # MoCE-IR 31.34 / MoCE-IR-S 30.94 (arXiv 2411.18466 Tab.1); HOGformer-L
    # 31.91 (arXiv 2504.09377 Tab.3); DFPIR 31.87 (arXiv 2505.12630 Tab.1, and
    # encoded in the released checkpoint's own filename, "p_h31.87").
    "AdaIR":     31.06,
    "PromptIR":  30.58,
    "MoCE-IR":   31.34,
    "MoCE-IR-S": 30.94,
    "AirNet":    27.94,
    "HOGformer": 31.91,
    "DFPIR":     31.87,
    # StarIR-B 30.89 (TPAMI 2026 Tab.XIV, "COMPARISONS IN THE THREE-TASK SETTING
    # OF ALL-IN-ONE IMAGE RESTORATION"; read from the CC-BY published version
    # mirrored at liu.diva-portal.org diva2:2076770, DOI 10.1109/TPAMI.2026.3672465.
    # NOT the 5-task Tab.XIII value of 30.46). DSwinIR 31.86 (arXiv 2504.04869v2
    # Tab.II, "Setting 1: three distinct degradation tasks"; NOT the 5-task
    # Tab.III value of 30.09).
    "StarIR":    30.89,
    "DSwinIR":   31.86,
}


def stem(name):
    return os.path.splitext(os.path.basename(str(name)))[0].split("_")[0]


def _strip(sd, prefix):
    """Take the network's own weights out of a Lightning checkpoint.

    A Lightning module holds the network under net. alongside anything else
    it registered -- HOGformer's checkpoint also carries three cri_HOGloss.
    buffers belonging to its TRAINING LOSS, which are not part of the model. If
    any key is under net., those keys and only those are the model.
    """
    if any(k.startswith(prefix) for k in sd):
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    return dict(sd)


def _sd(path, key="state_dict"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck[key] if isinstance(ck, dict) and isinstance(ck.get(key), dict) else ck
    return _strip(sd, "net.")


LAST_NPARAMS = [None]


def _check(model, sd, expect_ckpt_total=None, tag=""):
    """Load strictly, then verify the checkpoint is the one we think it is.

    strict=True is the real guarantee: any missing/unexpected key means the
    architecture we built is not the one these weights were trained with, and we
    stop rather than patch. expect_ckpt_total is the total element count of
    the released state dict (parameters + buffers) recorded when the weights were
    catalogued -- it catches a swapped or truncated file.
    """
    model.load_state_dict(sd, strict=True)
    total = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    n = sum(p.numel() for p in model.parameters())
    LAST_NPARAMS[0] = n
    print("  %s loaded strictly: %.2fM params (ckpt tensors %.2fM)"
          % (tag, n / 1e6, total / 1e6))
    if expect_ckpt_total and total != expect_ckpt_total:
        raise RuntimeError("%s: checkpoint holds %d elements, expected %d"
                           % (tag, total, expect_ckpt_total))
    model.eval().requires_grad_(False)
    return model


def _pad_to_factor(m, factor):
    """Run m with reflect padding to a multiple of factor, then crop back.

    Our loader centre-crops every test image to a multiple of 16, which is
    AdaIR's own test convention and what the other seven methods were scored
    under. StarIR's FSAS patch attention needs the level-3 feature map to divide
    by its patch_size of 8, i.e. the input must divide by 32, so 400x544 is
    rejected. This is the SAME reflect-pad-and-crop that StarIR's own
    All_in_One/test.py:82-92 applies (factor = 32), so the model sees exactly
    what its authors' test script feeds it and the metric is still computed on
    the unpadded image. It is a divisibility fix, not an architecture change.
    """
    import torch.nn.functional as F

    def run(x):
        h, w = x.shape[-2:]
        ph = (factor - h % factor) % factor
        pw = (factor - w % factor) % factor
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return m(x)[:, :, :h, :w]
    return run


# --------------------------------------------------------------------------
# builders: each returns (callable(NCHW)->NCHW, n_params)
# --------------------------------------------------------------------------
def build_promptir():
    sys.path.insert(0, f"{TP}/PromptIR")
    from net.model import PromptIR
    m = PromptIR(decoder=True)
    _check(m, _sd(f"{TP}/PromptIR/weights/promptir_allinone_3task.ckpt"),
           35592263, "PromptIR")
    return m.to(DEV)


def _build_moce(variant, dim, expect):
    sys.path.insert(0, f"{TP}/MoCE-IR/src")
    # moce_ir.py imports fvcore at module level purely for its own __main__
    # FLOP-counting demo (lines 874-875); nothing in the model uses it. A stub
    # satisfies the import WITHOUT installing into the training envs and without
    # touching a single line of the architecture.
    import types
    if "fvcore" not in sys.modules:
        fv = types.ModuleType("fvcore"); fvnn = types.ModuleType("fvcore.nn")
        fvnn.FlopCountAnalysis = fvnn.flop_count_table = None
        fv.nn = fvnn
        sys.modules["fvcore"], sys.modules["fvcore.nn"] = fv, fvnn
    from net.moce_ir import MoCEIR, FFTAttention
    # Hyper-parameters are options.py's defaults for this --model, which is what
    # the README's test command uses (it passes no architecture flags).
    m = MoCEIR(dim=dim, num_blocks=[4, 6, 6, 8], num_dec_blocks=[2, 4, 4],
               levels=4, heads=[1, 2, 4, 8], num_refinement_blocks=4,
               topk=1, num_experts=4, rank=2, with_complexity=False,
               depth_type="constant", stage_depth=[1, 1, 1], rank_type="spread",
               complexity_scale="max", expert_layer=FFTAttention)
    ck = f"{TP}/MoCE-IR/weights/checkpoints/{variant}/last.ckpt"
    _check(m, _sd(ck), expect, variant)
    return m.to(DEV)


def build_moce_ir():
    return _build_moce("MoCE_IR_AIO3", 48, 25353836)


def build_moce_ir_s():
    return _build_moce("MoCE_IR_S_AIO3", 32, 11477792)


def build_hogformer():
    sys.path.insert(0, f"{TP}/HOGformer/settingIII&IV")
    from net.model import HOGformer
    m = HOGformer()                      # test.py:156 builds it with defaults
    _check(m, _sd(f"{TP}/HOGformer/weights/HOGformer_3task.pth"),
           16742124, "HOGformer")  # 16742151 ckpt total - 27 loss-buffer elements
    return m.to(DEV)


def _install_mmcv_shim():
    """Provide mmcv.ops.modulated_deform_conv2d from torchvision.

    AirNet's DCN_layer (third_party/AirNet/net/deform_conv.py:31) calls mmcv's
    modulated deformable convolution. mmcv ships no wheel compatible with this
    box's torch 2.5.1+cu124 (the cu121/torch2.1 wheel imports with an undefined
    ATen symbol) and building it from source would load the CPU while three
    training jobs are running.

    torchvision.ops.deform_conv2d is the SAME operator: both mmcv and
    torchvision implement DCNv2 from the original CUDA kernel, with the same
    offset layout (y,x interleaved per kernel tap: channel 2*(i*kw+j) is
    the y offset of tap (i,j), channel 2*(i*kw+j)+1 the x offset) and the
    same mask layout. This substitutes the op, not the architecture: AirNet's
    own source file is untouched, and every weight is the released one.

    It is VERIFIED rather than assumed by scripts/airnet_shim_check.py,
    which scores the
    same checkpoint on BSD68 and Rain100L and checks it against AirNet's own
    published numbers. A wrong offset layout does not cost a few tenths, it
    destroys the output.
    """
    import types
    from torchvision.ops import deform_conv2d

    def modulated_deform_conv2d(inp, offset, mask, weight, bias=None, stride=1,
                                padding=0, dilation=1, groups=1, deform_groups=1):
        if groups != 1:
            raise NotImplementedError("shim covers groups=1 only (AirNet's case)")
        return deform_conv2d(inp, offset, weight, bias, stride, padding,
                             dilation, mask)

    mmcv = types.ModuleType("mmcv"); ops = types.ModuleType("mmcv.ops")
    ops.modulated_deform_conv2d = modulated_deform_conv2d
    mmcv.ops = ops
    sys.modules["mmcv"], sys.modules["mmcv.ops"] = mmcv, ops


def build_airnet():
    _install_mmcv_shim()
    sys.path.insert(0, f"{TP}/AirNet")
    from net.model import AirNet

    class _Opt:
        # encoder.py:56 sizes MoCo queue as batch_size*256; the released
        # checkpoint holds a 1280-long queue, i.e. AirNet trained at batch_size=5.
        # The queue is a training buffer, unused at inference, but strict
        # loading demands the shape match, so it is set from the checkpoint.
        batch_size = 5
    m = AirNet(_Opt())
    _check(m, _sd(f"{TP}/AirNet/ckpt/All.pth"), 9263388, "AirNet")
    m = m.to(DEV)
    return lambda x: m(x_query=x, x_key=x)   # test.py:53 inference call


def build_dfpir():
    sys.path.insert(0, f"{TP}/DFPIR")
    import clip
    from net.model import ChannelShuffle_skip_textguaid
    m = ChannelShuffle_skip_textguaid(device=DEV)
    ck = sorted(glob.glob(f"{TP}/DFPIR/weights/DFPIR-3D_*.pth.tar"))[0]
    sd = _sd(ck)
    # The released checkpoint carries 12 leftover scalars, , from a four-branch version of Topm_CrossAttention_Restormer.
    # The RELEASED architecture keeps only  (model.py:368) and never reads
    # the other three. Dropping them is not an architecture change: every
    # parameter the released forward pass uses is present (zero missing keys,
    # asserted below), and the model is left exactly as its authors published it.
    dead = [k for k in sd if k.endswith((".select_attn.attn1", ".select_attn.attn2",
                                         ".select_attn.attn3"))]
    if len(dead) != 12 or any(sd[k].numel() != 1 for k in dead):
        raise RuntimeError("DFPIR: unexpected extra keys %s" % dead)
    for k in dead:
        sd.pop(k)
    print("  DFPIR: dropped 12 unused select_attn.attn1/2/3 scalars")
    _check(m, sd, 31104761, "DFPIR")   # 31104773 ckpt total - 12 dead scalars
    m = m.to(DEV)
    # DFPIR conditions on a CLIP text embedding of the degradation description;
    # test_3D_DFPIR.py uses inputext[4] for the dehazing split.
    clip_model, _ = clip.load("ViT-B/32", device=DEV)
    clip_model.eval().requires_grad_(False)
    tok = clip.tokenize(["Hazy degradation with normal haze"]).to(DEV)
    with torch.no_grad():
        text_code = clip_model.encode_text(tok).float()
    return lambda x: m(x, text_code)


def build_starir():
    """StarIR (TPAMI 2026), three-degradation all-in-one checkpoint.

    All_in_One/test.py:141 is StarIRModel().load_from_checkpoint(ckpt), and
    StarIRModel.__init__ (test.py:18-21) is exactly `self.net = StarIR()` with
    no arguments -- so the released StarIR-AIO-3D.ckpt belongs to
    net/model.py:231 StarIR() at its own declared defaults. No hyper-parameter
    is chosen here; strict loading is what proves it.
    """
    sys.path.insert(0, TP + "/StarIR/All_in_One")
    from net.model import StarIR
    m = StarIR()
    _check(m, _sd(TP + "/StarIR/weights/aio_folder/StarIR-AIO-3D.ckpt"),
           8815536, "StarIR")
    return _pad_to_factor(m.to(DEV), 32)


def build_bioir():
    """BioIR (NeurIPS 2025), three-degradation all-in-one checkpoint.

    Same pattern: All_in_One/test.py:136 builds BioIRModel(), whose __init__ is
    `self.net = BioIR()` at net/model.py:226 defaults.
    """
    sys.path.insert(0, TP + "/BioIR/All_in_One")
    from net.model import BioIR
    m = BioIR()
    _check(m, _sd(TP + "/BioIR/weights/BioIR3D.ckpt"), 15847328, "BioIR")
    return m.to(DEV)


BUILDERS = {
    "PromptIR": build_promptir,
    "MoCE-IR": build_moce_ir,
    "MoCE-IR-S": build_moce_ir_s,
    "HOGformer": build_hogformer,
    "AirNet": build_airnet,
    "DFPIR": build_dfpir,
    "StarIR": build_starir,
    "BioIR": build_bioir,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--outputs", default=None, help=(
        "Score a directory of ALREADY-RESTORED images instead of running a "
        "model. Some authors release their restored SOTS outputs but not the "
        "3-task weights (DSwinIR). Each output is matched to the test pair by "
        "filename stem, put through the same crop-to-multiple-of-16 loader and "
        "the same metric, and the model becomes the identity -- so the overlap "
        "split is identical to every other row. The one difference from a live "
        "forward pass is that these images are 8-bit PNGs, i.e. the authors' "
        "float output already quantised; that costs a few hundredths of a dB "
        "and it costs it equally on the overlap and disjoint halves, so the "
        "inflation this row reports is unaffected."))
    a = ap.parse_args()

    train_scenes = {os.path.splitext(f)[0] for f in os.listdir(TRAIN_CLEAR)}
    print("OTS training clear scenes: %d" % len(train_scenes))

    if a.outputs:
        from src.data.datasets import load_rgb_uint8, to_tensor, CROP_BASE
        import pathlib
        out = {p.stem: p for p in sorted(pathlib.Path(a.outputs).iterdir())
               if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")}
        base = list(build_dataset("dehaze", FULL))
        missing = [n for n, _, _ in base if n not in out]
        if missing:
            raise RuntimeError("%s: no released output for %d images, e.g. %s"
                               % (a.method, len(missing), missing[:3]))
        ds = [(n, to_tensor(load_rgb_uint8(out[n], CROP_BASE)), c)
              for n, _, c in base]
        model = lambda x: x
        n_params = None
        print("scoring %d released output images from %s" % (len(ds), a.outputs))
    else:
        model = BUILDERS[a.method]()
        n_params = LAST_NPARAMS[0]
        ds = list(build_dataset("dehaze", FULL))
    print("SOTS-outdoor images: %d" % len(ds))
    res = evaluate(model, iter(ds), name=a.method, config=ADAIR_DEFAULT,
                   device=DEV, keep_per_image=True, progress=False)

    rows = [(r["name"], float(r["psnr"]), float(r["ssim"])) for r in res.per_image]
    ov = [(p, s) for n, p, s in rows if stem(n) in train_scenes]
    di = [(p, s) for n, p, s in rows if stem(n) not in train_scenes]
    mean = lambda v, i: sum(x[i] for x in v) / len(v) if v else None

    rec = {
        "published_sots": PUBLISHED.get(a.method),
        "n_params": n_params,
        "source": ("released restored images: %s" % a.outputs) if a.outputs
                  else "our forward pass on the released checkpoint",
        "full":     {"n": len(rows), "psnr": float(res.psnr), "ssim": float(res.ssim)},
        "overlap":  {"n": len(ov), "psnr": mean(ov, 0), "ssim": mean(ov, 1)},
        "disjoint": {"n": len(di), "psnr": mean(di, 0), "ssim": mean(di, 1)},
    }
    rec["inflation_full_minus_disjoint"] = rec["full"]["psnr"] - rec["disjoint"]["psnr"]
    rec["memorisation_gap"] = rec["overlap"]["psnr"] - rec["disjoint"]["psnr"]
    rec["per_image"] = {n: round(p, 4) for n, p, s in rows}

    print("  FULL     n=%-4d %.4f" % (rec["full"]["n"], rec["full"]["psnr"]))
    print("  DISJOINT n=%-4d %.4f" % (rec["disjoint"]["n"], rec["disjoint"]["psnr"]))
    print("  OVERLAP  n=%-4d %.4f" % (rec["overlap"]["n"], rec["overlap"]["psnr"]))
    print("  inflation %+.4f   memorisation gap %+.4f"
          % (rec["inflation_full_minus_disjoint"], rec["memorisation_gap"]))

    all_rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    all_rec[a.method] = rec
    json.dump(all_rec, open(OUT, "w"), indent=2)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
