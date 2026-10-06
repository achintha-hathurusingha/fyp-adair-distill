import glob, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/minura/fyp-adair-distill"); os.chdir("/home/minura/fyp-adair-distill")
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.data.datasets import load_rgb_uint8, to_tensor
torch.set_num_threads(8)
t = load_teacher(teacher_checkpoint("all_in_one"), device="cpu").eval()
test = [(p, glob.glob(f"data/test/dehaze/sots_clean/target/{os.path.basename(p).split('_')[0]}.*")[0])
        for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[::11]]
ps, bs = [], []
for p, q in test:
    x, y = to_tensor(load_rgb_uint8(p))[None], to_tensor(load_rgb_uint8(q))[None]
    hh, ww = (min(x.shape[-2], y.shape[-2]) // 16) * 16, (min(x.shape[-1], y.shape[-1]) // 16) * 16
    x, y = x[..., :hh, :ww], y[..., :hh, :ww]
    with torch.no_grad():
        o = t(x).clamp(0, 1)
    ps.append(float(10 * torch.log10(1 / F.mse_loss(o, y)))); bs.append(float((o - y).mean()))
print(f"TEACHER adair3d  test n={len(test)}  psnr {np.mean(ps):.3f}  bias {np.mean(bs):+.4f}")
