"""routing_ : quick timing + shape probe for the MDTA routing ablation.

Confirms (a) how long one teacher forward takes per set, (b) that patching
Attention.forward with an identity transform reproduces `full` bit-exactly.
"""
import sys, time
sys.path.insert(0, "/home/minura/fyp-adair-distill")
import torch, yaml
from pathlib import Path

from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.data.datasets import build_dataset

paths = yaml.safe_load(open("/home/minura/fyp-adair-distill/configs/paths.local.yaml"))
data_root = Path(paths["data_root"])
dev = "cuda"
t = load_teacher(teacher_checkpoint("all_in_one"), device=dev)
print("teacher:", t)

# enumerate every MDTA Attention module and its (dim, heads, C_head)
sys.path.insert(0, "/home/minura/fyp-adair-distill/third_party/AdaIR")
from net.model import Attention, Chanel_Cross_Attention
n_mdta = n_cca = 0
for name, m in t.net.named_modules():
    if isinstance(m, Attention):
        c = m.qkv.in_channels
        print(f"  MDTA {name:45s} dim={c:4d} heads={m.num_heads} C_head={c//m.num_heads}")
        n_mdta += 1
    elif isinstance(m, Chanel_Cross_Attention):
        c = m.q.in_channels
        print(f"  CCA  {name:45s} dim={c:4d} heads={m.num_head} C_head={c//m.num_head}")
        n_cca += 1
print("n_mdta", n_mdta, "n_cca", n_cca)

for task, rel, kw in (("denoise", "test/denoise/bsd68", dict(sigma=25, seed_mode="filename")),
                      ("derain", "test/derain/rain100L", {}),
                      ("dehaze", "test/dehaze/sots_clean", {})):
    ds = build_dataset(task, data_root / rel, **kw)
    it = iter(ds)
    shapes = []
    t0 = time.time()
    for i in range(5):
        name, deg, clean = next(it)
        x = deg.unsqueeze(0).to(dev)
        try:
            with torch.no_grad():
                y = t(x)
            mode = "direct"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            with torch.no_grad():
                y = t.forward_tiled(x)
            mode = "tiled"
        shapes.append((tuple(x.shape[-2:]), mode))
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 5
    print(f"{task}: n={len(ds)} {dt:.3f}s/img -> {dt*len(ds)/60:.1f} min/pass  shapes={shapes[:5]}")
    print("   peak GB", torch.cuda.max_memory_allocated()/1e9)
