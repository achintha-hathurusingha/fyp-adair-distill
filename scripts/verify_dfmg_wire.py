import sys, yaml, hashlib, torch
sys.path.insert(0, ".")
from src.models.student_v3 import build_student_v3
def sig(cfg):
    m = build_student_v3(cfg)
    shapes = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
    return sum(p.numel() for p in m.parameters()), hashlib.sha256(str(shapes).encode()).hexdigest()[:16]
base = yaml.safe_load(open("configs/train/b0v3.yaml"))["arch"]
n0, h0 = sig(dict(base))
on = dict(base); on["use_decoder_freq_mining"] = True
n1, h1 = sig(on)
print(f"  OFF (default): {n0:,}  sig {h0}")
print("  default vs b0v3 7,447,331:", "UNCHANGED" if n0 == 7447331 else "CHANGED!!")
print(f"  ON  (+DFMG):   {n1:,}   added {n1-n0:,}  (+{100*(n1-n0)/n0:.2f}%)")
x = torch.randn(1, 3, 64, 64)
m = build_student_v3(on).eval()
with torch.no_grad():
    y = m(x)
print(f"  forward ON: {tuple(x.shape)} -> {tuple(y.shape)}", "OK" if y.shape == x.shape else "SHAPE ERR")
# train mode: DFC heads reachable
mt = build_student_v3(on).train()
with torch.no_grad():
    mt(x)
ndfc = sum(1 for _, mod in mt.named_modules() if mod.__class__.__name__ == "DecoderFreqMiningGate")
print(f"  DFMG gates instantiated: {ndfc}")
