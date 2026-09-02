"""Gate-G1 op-coverage + param cost for the Decoder Frequency-Mining Gate."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/minura/fyp-adair-distill")
import torch
from pathlib import Path
from src.models.decoder_freq_mining import DecoderFreqMiningGate
from src.export.op_coverage import coverage_table

# decoder stage widths in StudentV3 are [128,64,32,16]; DFMG goes at the two
# highest-res stages (32, 16), matching the streak-gate placement.
print(f"{'stage C':>8}{'B':>3}{'K':>3}{'params':>10}   Gate-G1 verdict")
print("-"*60)
tot = 0
for C in (32, 16):
    m = DecoderFreqMiningGate(C, bands=4, kernel=7, dfc_head=True).eval()  # eval drops dfc_head from graph
    p = sum(t.numel() for t in m.parameters())
    tot += p
    x = torch.randn(1, C, 64, 64)
    onnx = Path(f"/tmp/dfmg_{C}.onnx")
    torch.onnx.export(m, x, str(onnx), opset_version=17, do_constant_folding=True)
    headers, rows, risks = coverage_table(onnx)
    ops = sorted({r[0] for r in rows})
    bad = {b: {k: sorted(set(v)) for k, v in r.items() if v} for b, r in risks.items()}
    bad = {b: r for b, r in bad.items() if r}
    verdict = "ALL SUPPORTED (0 UNKNOWN/CAUTION)" if not bad else str(bad)
    print(f"{C:>8}{4:>3}{7:>3}{p:>10,}   {verdict}")
print(f"\n  ops emitted: {ops}")
print(f"  total added by 2 DFMG gates: {tot:,} params")
print(f"  StudentV3 baseline: 7,447,331  ->  {'+%.2f%%'%(100*tot/7447331)}")
# training-mode sanity: dfc_head active, band_power works
mt = DecoderFreqMiningGate(32, bands=4, kernel=7).train()
y = mt(torch.randn(2,32,16,16)); d = mt.pop_dfc(); bp = mt.band_power(torch.randn(2,32,16,16))
print(f"\n  train mode: out {tuple(y.shape)}  dfc_pred {tuple(d.shape)}  band_power {tuple(bp.shape)}")
