import sys, os, json
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(12)
from PIL import Image
from src.train.train import build_model
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint
from src.eval.metrics import ADAIR_DEFAULT, psnr as psnr_fn
D = os.environ["CDD11_ROOT"]  # the CDD-11 test folder, e.g. <datasets>/CDD-11/test
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("S48 iteration", ck["iteration"])
st = build_model(ck["config"]); e = ck["ema"]; e = e.get("shadow", e)
st.load_state_dict({**ck["model"], **e}); st.eval()
te = load_teacher(teacher_checkpoint("all_in_one"), device="cpu")
def run(m, x):
    h, w = x.shape[-2:]; ph, pw = (-h) % 16, (-w) % 16
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect")
    global NT
    try: y = m(xp)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); NT += 1; y = m.forward_tiled(xp, tile=512, overlap=64)
    return y[..., :h, :w]
out = {}
NT = 0
for cat in sys.argv[2].split(","):
    fs = sorted(os.listdir(f"{D}/{cat}"))[::4]
    acc = {k: [] for k in ("S48", "teacher")}
    mi = []; mc = []
    for f in fs:
        a = np.asarray(Image.open(f"{D}/{cat}/{f}").convert("RGB"), np.float32) / 255
        c = np.asarray(Image.open(f"{D}/clear/{f}").convert("RGB"), np.float64) / 255
        x = torch.from_numpy(a).permute(2, 0, 1)[None]
        mi.append(a.mean()); mc.append(c.mean())
        with torch.no_grad():
            for tag, m in (("S48", st), ("teacher", te)):
                p = run(m, x)[0].float().cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                b = (c - p).mean()
                acc[tag].append((p.mean(), b, psnr_fn(p, c, ADAIR_DEFAULT), psnr_fn(p + b, c, ADAIR_DEFAULT)))
        acc.setdefault("input", []).append((a.mean(), (c - a).mean(), psnr_fn(a.astype(np.float64), c, ADAIR_DEFAULT), 0))
    print(flush=True); print(f"== {cat} (n={len(fs)})  GT mean {np.mean(mc)*255:.1f}/255")
    for tag in ("input", "S48", "teacher"):
        v = np.array(acc[tag])
        print(f"  {tag:8s} mean {v[:,0].mean()*255:6.1f}/255  too-dark-by {v[:,1].mean()*255:+6.1f} (median {np.median(v[:,1])*255:+5.1f})  "
              f"darker-than-GT {np.mean(v[:,1]>0):4.0%}  PSNR {v[:,2].mean():6.2f}" + (f"  +offset {v[:,3].mean():6.2f}" if tag != "input" else ""))
    print(f"  (teacher fell back to 512px tiles on {NT} images so far)", flush=True)
    out[cat] = {t: np.array(v).tolist() for t, v in acc.items()}
json.dump(out, open(sys.argv[3], "w"))
