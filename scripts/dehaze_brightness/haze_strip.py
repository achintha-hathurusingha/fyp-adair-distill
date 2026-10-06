"""Dehaze strip on sots_clean (the dehaze validation set): hazy | S11-W24-KD 3-seed pixel average |
S47 | S48 | AdaIR teacher (all_in_one, the KD teacher) | GT. Students use EMA weights (what validation
scores). Same dataset loader and metric as validation. Rows span S48's brightness error range."""
import sys, os, json
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from src.train.train import build_model
from src.data.datasets import build_dataset
from src.models.teacher_wrapper import load_teacher
from src.utils.config import teacher_checkpoint, REPO_ROOT, load_paths
from src.eval.metrics import ADAIR_DEFAULT, psnr as psnr_fn
torch.set_num_threads(8)
NAMES = sys.argv[1].split(","); OUT = sys.argv[2]
root = load_paths()["data_root"]; root = root if os.path.isabs(root) else str(REPO_ROOT / root)
S11 = ["runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth",
       "runs/s11_w24_kd_s1/S11-W24-KD/S11-W24-KD_seed1_20260904_222211/last.pth",
       "runs/s11_w24_kd_s2/S11-W24-KD/S11-W24-KD_seed2_20260906_072533/last.pth"]
S47 = "runs/1p5b/S47-WAVSUB/S47-WAVSUB_seed0_20260927_175446/last.pth"
S48 = sys.argv[3]
def student(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]); e = ck["ema"]; e = e.get("shadow", e)
    m.load_state_dict({**ck["model"], **e}); return m.eval(), ck["iteration"]
models = {}
for i, p in enumerate(S11): models[f"s11_{i}"] = student(p)
models["S47"] = student(S47); models["S48"] = student(S48)
teacher = load_teacher(teacher_checkpoint("all_in_one"), device="cpu").eval()
want = set(NAMES); samples = {}
for name, deg, clean in build_dataset("dehaze", f"{root}/test/dehaze/sots_clean"):
    if name in want: samples[name] = (deg, clean)
np_ = lambda t: t.clamp(0, 1).numpy().transpose(1, 2, 0).astype(np.float64) if isinstance(t, torch.Tensor) else t
def stats(p, c):
    return psnr_fn(p, c, ADAIR_DEFAULT), (c - p).mean() * 255
cols = ["Hazy input", "S11-W24-KD (3-seed avg)", f"S47-WAVSUB {models['S47'][1]//1000}k",
        f"S48-ENCKD {models['S48'][1]//1000}k", "AdaIR teacher (KD)", "Ground truth"]
W = 300; font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
rows_img, table = [], []
with torch.no_grad():
    for name in NAMES:
        deg, clean = samples[name]; x = deg.unsqueeze(0); c = clean.numpy().transpose(1, 2, 0).astype(np.float64)
        raw = {k: m[0](x)[0].float().numpy().transpose(1, 2, 0).astype(np.float64) for k, m in models.items()}
        raw["teacher"] = teacher(x)[0].float().numpy().transpose(1, 2, 0).astype(np.float64)
        s11seeds = [stats(raw[f"s11_{i}"], c)[0] for i in range(3)]
        outs = [np_(deg), np.mean([raw[f"s11_{i}"] for i in range(3)], 0), raw["S47"], raw["S48"], raw["teacher"], c]
        h, w = c.shape[:2]; H = int(round(h * W / w)); panels = []; rec = {"name": name}
        for j, (col, o) in enumerate(zip(cols, outs)):
            im = Image.fromarray((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((W, H), Image.LANCZOS)
            band = Image.new("RGB", (W, 34), (20, 20, 20)); d = ImageDraw.Draw(band)
            if j == 5:
                d.text((5, 2), f"Ground truth  ({name})", fill="white", font=font)
                d.text((5, 18), f"mean {c.mean()*255:.1f}/255", fill=(200, 200, 200), font=small)
            else:
                p, b = stats(o, c); rec[col] = {"psnr": round(p, 2), "too_dark_by_255": round(b, 1)}
                d.text((5, 2), f"{col}  {p:.2f} dB", fill="white", font=font)
                colr = (255, 140, 120) if b > 2 else ((140, 190, 255) if b < -2 else (190, 230, 190))
                d.text((5, 18), f"{'darker' if b > 0 else 'brighter'} than GT by {abs(b):.1f}/255", fill=colr, font=small)
            pane = Image.new("RGB", (W, H + 34)); pane.paste(band, (0, 0)); pane.paste(im, (0, 34)); panels.append(pane)
        rec["s11_seed_psnrs"] = [round(v, 2) for v in s11seeds]
        row = Image.new("RGB", (W * 6 + 5 * 4, H + 34), (255, 255, 255))
        for j, pn in enumerate(panels): row.paste(pn, (j * (W + 4), 0))
        rows_img.append(row); table.append(rec); print(json.dumps(rec), flush=True)
title_h = 40; tot_h = title_h + sum(r.height + 6 for r in rows_img)
canvas = Image.new("RGB", (rows_img[0].width, tot_h), (255, 255, 255)); d = ImageDraw.Draw(canvas)
tf = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
d.text((6, 4), "SOTS-outdoor (sots_clean, dehaze validation set) - rows ordered from S48's darkest output to its brightest", fill="black", font=tf)
d.text((6, 22), "file name = id_airlight_beta.  Red = output darker than GT by >2/255, blue = brighter, green = within 2/255. Students: EMA weights.", fill=(60, 60, 60), font=small)
y = title_h
for r in rows_img: canvas.paste(r, (0, y)); y += r.height + 6
canvas.save(OUT); json.dump(table, open(OUT.replace(".png", ".json"), "w"), indent=1); print("wrote", OUT, canvas.size)
