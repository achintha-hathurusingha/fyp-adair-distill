"""Variant D: no slicing, no squeeze. Bank as ONE grouped conv; sum as a grouped 1x1.
Ops should reduce to Conv / GlobalAveragePool / Relu / Sigmoid / Mul only."""
import torch, torch.nn as nn, torch.nn.functional as F, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, "/home/minura/fyp-adair-distill")
from src.export.op_coverage import coverage_table

class AdaptiveBandGate(nn.Module):
    """y = sum_b a_b(x) . (g_b * x)   -- exактly band-constant spectral masking (verified 8.9e-16),
    but every conv is STATIC so it exports; only the scalars a_b depend on x."""
    def __init__(s, C=32, K=5, B=4, r=4):
        super().__init__()
        s.C, s.B = C, B
        # depthwise bank: C channels -> B*C, groups=C  => B fixed kernels per channel
        s.bank = nn.Conv2d(C, B*C, K, padding=K//2, groups=C, bias=False)
        s.sq   = nn.Conv2d(C, max(C//r, 8), 1)
        s.ex   = nn.Conv2d(max(C//r, 8), B*C, 1)
        s.act  = nn.ReLU(inplace=True)
        s.gate = nn.Sigmoid()
        # band recombination: grouped 1x1 back to C  => the "sum over b"
        s.mix  = nn.Conv2d(B*C, C, 1, groups=C, bias=False)
        s.out  = nn.Conv2d(C, C, 1)
    def forward(s, x):
        a = s.gate(s.ex(s.act(s.sq(F.adaptive_avg_pool2d(x, 1)))))   # n, B*C, 1, 1
        return s.out(s.mix(s.bank(x) * a))

m = AdaptiveBandGate().eval()
x = torch.randn(1, 32, 64, 64)
p = Path("/tmp/bg_D.onnx"); torch.onnx.export(m, x, str(p), opset_version=17, do_constant_folding=True)
headers, rows, risks = coverage_table(p)
print("ops:", sorted({r[0] for r in rows}))
bad = {b: {k: sorted(set(v)) for k, v in r.items() if v} for b, r in risks.items()}
bad = {b: r for b, r in bad.items() if r}
print("VERDICT:", "ALL SUPPORTED on qnn/tflite/tensorrt" if not bad else bad)
print(f"params (C=32,K=5,B=4): {sum(q.numel() for q in m.parameters()):,}")
sd = AdaptiveBandGate(C=48, K=11, B=6)
print(f"params (C=48,K=11,B=6): {sum(q.numel() for q in sd.parameters()):,}")
