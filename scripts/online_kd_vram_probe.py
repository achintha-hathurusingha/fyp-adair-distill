"""Partially-live AdaIR: freeze the encoder, let only the late blocks adapt.

Fully live is ruled out (~3.4 GB per sample, so ~54 GB at our batch 16). But activation
memory is only stored for layers that need gradients, so unfreezing a suffix of the network
costs far less while still letting the teacher move toward the student -- which is the
whole point of online distillation.
"""
import os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import torch
from src.utils.config import REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "third_party" / "AdaIR"))
from net.model import AdaIR

PATCH, BATCH = 128, 16
m = AdaIR().cuda()
kids = [n for n, _ in m.named_children()]
print("  GPU free %.1f GB | patch %d batch %d fp32" % (torch.cuda.mem_get_info()[0] / 1e9, PATCH, BATCH))
print("  AdaIR top-level blocks (%d): %s" % (len(kids), ", ".join(kids)))

x = torch.randn(BATCH, 3, PATCH, PATCH, device="cuda")
for k in (0, 1, 2, 3, 4):
    m.requires_grad_(False)
    live = kids[-k:] if k else []
    for n in live:
        getattr(m, n).requires_grad_(True)
    npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        y = m(x); y = y[0] if isinstance(y, (tuple, list)) else y
        if k:
            y.float().pow(2).mean().backward()
        torch.cuda.synchronize()
        g = torch.cuda.max_memory_allocated() / 1e9
        print("  last %d block(s) live (%6.2fM trainable): %6.2f GB  + student 3.16 = %5.2f GB   %s"
              % (k, npar / 1e6, g, g + 3.16, "FITS" if g + 3.16 < 23 else "too big"))
    except RuntimeError:
        print("  last %d block(s) live (%6.2fM trainable): OOM" % (k, npar / 1e6))
    m.zero_grad(set_to_none=True)
