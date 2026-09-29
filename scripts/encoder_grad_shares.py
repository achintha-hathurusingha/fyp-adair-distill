"""Per-task gradient norm share BY STAGE (stem, enc0..enc3, downs, middle, ups, dec0..dec3).

Stage 0 of the encoder-block plan (reports/encoder_blocks/STATE_2026-09-28.md): does a
block placed in the encoder receive any derain signal? The first measurement
(reports/derain_arm_design.md §2b, S11-W24-KD s0, GT term only) put derain at 1.8 % of the
stem's gradient and 3.5 % of the encoders'. This re-measures it per stage, optionally with
S47's wavelet-subband term added on the derain samples, on any checkpoint.

CPU, inference-sized batches, no training. Same sampling as the original helper
(/tmp/derainarm_gradgroups.py): NB batches x NPER crops per task, rng 4321.

    python scripts/encoder_grad_shares.py --ckpt runs/.../last.pth [--wav] [--nb 12]
"""
import argparse, itertools, json, os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import numpy as np
import torch

from src.data.build import MultiTaskTrainDataset, resolve_task_sources
from src.losses.reconstruction import CharbonnierLoss
from src.losses.wavelet import wavelet_subband_loss
from src.train.train import build_model
from src.utils.config import load_paths

TASKS = ["denoise", "derain", "dehaze"]


def stage(name):
    t = name.split(".")
    if t[0] == "intro":
        return "stem"
    if t[0] == "encoders":
        return f"enc{t[1]}"
    if t[0] == "downs":
        return "downs"
    if t[0] in ("middle_blks", "mid_strip"):
        return "middle"
    if t[0] == "ups":
        return "ups"
    if t[0] == "decoders":
        return f"dec{t[1]}"
    return "dec_extra" if t[0] in ("dec_strip", "streak_gates") else t[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wav", action="store_true", help="add S47's wavelet term on derain crops")
    ap.add_argument("--nb", type=int, default=12)
    ap.add_argument("--nper", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(12)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg); model.load_state_dict(ck["model"]); model.eval()
    ds = MultiTaskTrainDataset(resolve_task_sources(cfg["data"]["tasks"], Path(load_paths()["data_root"])),
                               sigmas=tuple(cfg["data"]["sigmas"]), patch_size=cfg["data"]["patch_size"],
                               base_seed=0, cache_images=False)
    ranges = ds.task_ranges()
    crit = CharbonnierLoss(eps=cfg["loss"].get("eps", 1e-3))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    stages = list(dict.fromkeys(stage(n) for n, _ in named))

    def grad(task, idxs):
        model.zero_grad(set_to_none=True)
        xs, ys = zip(*[ds[i][:2] for i in idxs])
        x, y = torch.stack(xs), torch.stack(ys)
        out = model(x)
        loss = crit(out, y)
        if a.wav and task == "derain":
            loss = loss + 1.0 * wavelet_subband_loss(out, y, ["L1V", "L2V", "L3V"], degraded=x,
                                                     mask_thresh=8 / 255)
        loss.backward()
        return {s: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                              for n, p in named if stage(n) == s]) for s in stages}

    rng = np.random.default_rng(4321)
    acc = {s: {"norm": {t: [] for t in TASKS}, "cos": {}} for s in stages}
    for b in range(a.nb):
        gs = {t: grad(t, rng.choice(np.arange(ranges[t].start, ranges[t].stop), size=a.nper, replace=False))
              for t in TASKS}
        for s in stages:
            for t in TASKS:
                acc[s]["norm"][t].append(float(gs[t][s].norm()))
            for p, q in itertools.combinations(TASKS, 2):
                acc[s]["cos"].setdefault(f"{p}|{q}", []).append(
                    float(torch.nn.functional.cosine_similarity(gs[p][s][None], gs[q][s][None])))
        print(f"batch {b + 1}/{a.nb}", flush=True)

    print(f"\n{a.ckpt}\nloss: GT Charbonnier{' + wavelet (derain)' if a.wav else ''}; "
          f"{a.nb} x {a.nper} crops/task")
    print(f"{'stage':10s} {'params':>10s} | {'share dn':>8s} {'share dr':>8s} {'share dh':>8s} | dh/dr | cos dr|dh")
    rows = {}
    for s in stages:
        n = {t: float(np.mean(acc[s]["norm"][t])) for t in TASKS}
        tot = sum(n.values())
        c = acc[s]["cos"]["derain|dehaze"]
        rows[s] = dict(norm=n, share={t: n[t] / tot for t in TASKS},
                       params=sum(p.numel() for m, p in named if stage(m) == s),
                       cos_dr_dh=(float(np.mean(c)), float(np.std(c, ddof=1) / np.sqrt(len(c)))))
        r = rows[s]
        print(f"{s:10s} {r['params']:10,d} | {100 * r['share']['denoise']:7.1f}% {100 * r['share']['derain']:7.1f}% "
              f"{100 * r['share']['dehaze']:7.1f}% | {n['dehaze'] / max(n['derain'], 1e-12):5.1f}x | "
              f"{r['cos_dr_dh'][0]:+.3f}+-{r['cos_dr_dh'][1]:.3f}")
    out = a.out or f"reports/encoder_blocks/grad_shares_{Path(a.ckpt).parent.name}{'_wav' if a.wav else ''}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"ckpt": a.ckpt, "wav": a.wav, "nb": a.nb, "nper": a.nper, "stages": rows}, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
