"""routing_smoke.py -- verify the monkeypatch is faithful before trusting any number.

1. `full` mode output must equal the UNPATCHED teacher's output bit-exactly.
2. diag_renorm(A) must equal I for a row-stochastic A (so conditions 2 and 4 of
   the pre-registered plan are the SAME condition -- stated, not assumed).
3. mass bookkeeping for each transform: row sums and total mass.
"""
import sys
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/third_party/AdaIR")

import torch, yaml
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.data.datasets import build_dataset
import net.model as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"
paths = yaml.safe_load(open(REPO + "/configs/paths.local.yaml"))
data_root = Path(paths["data_root"])

ds = build_dataset("derain", data_root / "test/derain/rain100L")
name, deg, clean = next(iter(ds))
x = deg.unsqueeze(0).to(DEV)

t = load_teacher(teacher_checkpoint("all_in_one"), device=DEV)
with torch.no_grad():
    y_ref = t(x).clone()

import routing_ablate as RA
RA.STATE["mode"] = "full"
t2 = RA.make_teacher()
with torch.no_grad():
    y_patched = t2(x).clone()

d = (y_ref - y_patched).abs().max().item()
print("max |unpatched - patched(full)| =", d)
assert d == 0.0, "PATCH IS NOT FAITHFUL -- every number below would be wrong"
print("OK: patch is bit-exact in full mode")

# --- transform algebra on a real A
torch.manual_seed(0)
A = torch.softmax(torch.randn(1, 4, 48, 48, device=DEV) * 2, dim=-1)
for mode in ("identity", "diag_renorm", "diag_scaled", "row_mean", "shuffle"):
    B = RA._transform(A, mode, "x")
    eye = torch.eye(48, device=DEV).expand_as(A)
    print("%-12s rowsum[min,max]=[%.6f,%.6f] total=%.4f (A total=%.4f) "
          "maxdiff_vs_I=%.3e" % (mode, B.sum(-1).min(), B.sum(-1).max(),
                                 B.sum().item() / (A.shape[0] * A.shape[1]),
                                 A.sum().item() / (A.shape[0] * A.shape[1]),
                                 (B - eye).abs().max().item()))
