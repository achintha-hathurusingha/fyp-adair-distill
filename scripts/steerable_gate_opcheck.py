"""Op-type diff and MAC cost for the redesigned block, against the measured baseline."""
import json, sys, os
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import torch, onnx
from collections import Counter
from src.models.steerable_band_gate import SteerableBandGate
from src.models.decoder_freq_mining import DecoderFreqMiningGate

base = set(json.load(open("/tmp/base_w24_hist.json")).keys()) \
    if os.path.exists("/tmp/base_w24_hist.json") else None
print("  baseline op types loaded: %s" % (len(base) if base else "MISSING"))

def ops(mod, C):
    x = torch.randn(1, C, 64, 64)
    p = "/tmp/_blk.onnx"
    torch.onnx.export(mod.eval(), (x,), p, opset_version=17,
                      input_names=["input"], output_names=["output"])
    m = onnx.load(p)
    return Counter(n.op_type for n in m.graph.node)

for name, mod, C in (("SteerableBandGate k=11", SteerableBandGate(48, 4, 11), 48),
                     ("old DFMG k=7", DecoderFreqMiningGate(48, 4, 7), 48)):
    h = ops(mod, C)
    print("\n  %s -> %d nodes, %d op types" % (name, sum(h.values()), len(h)))
    print("    ops: %s" % dict(sorted(h.items())))
    if base:
        new = sorted(set(h) - base)
        print("    NEW op types vs baseline: %s" % (new if new else "NONE  <-- PASS"))

# MAC cost at the two decoder stages the block sits in
print("\n  === MAC cost, dense vs separable, at the stages the block occupies ===")
B, k = 4, 11
STAGES = [(48, 128, 128), (24, 256, 256)]   # (channels, H, W) at w24 decoder stages
BASE_MACS = None
try:
    from src.models.complexity import count_macs
    import yaml
    from src.models.student_v3 import build_student_v3
    arch = yaml.safe_load(open("configs/train/s11_w24_kd.yaml"))["arch"]
    BASE_MACS = count_macs(build_student_v3(arch), (1, 3, 256, 256))
    print("    baseline MACs: %.4g" % BASE_MACS)
except Exception as e:
    print("    (baseline MACs unavailable: %s)" % str(e)[:70])

for tag, per_band in (("dense k x k", k * k), ("rank-2 separable (2 * 2k)", 2 * 2 * k)):
    tot = sum(C * B * per_band * H * W for C, H, W in STAGES)
    line = "    %-26s bank = %.4g MACs" % (tag, tot)
    if BASE_MACS:
        line += "   (+%.2f%% of baseline)" % (100.0 * tot / BASE_MACS)
    print(line)
print("\n    NOTE: the block as written uses a DENSE Conv2d(C, B*C, k, groups=C).")
print("    The atoms are rank-2 FACTORABLE, but factoring only saves MACs if the")
print("    separable form is KEPT at inference. Merging branches back to one k x k conv")
print("    -- the reparameterisation property -- restores the dense cost by construction.")
