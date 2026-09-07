"""Why does DFMG have a large PER-SEED effect and no reproducible mean effect?

Hypothesis from reading the forward pass. The block computes

    bands = depthwise_conv(x)                       # C -> B*C
    power = global_avg_pool(bands * bands)          # SQUARED, unnormalised, spatially collapsed
    a     = sigmoid(excite(relu(squeeze(power))))   # one scalar per (band, channel)
    y     = out(merge(bands * a));  return x + y

Band power is a squared quantity with a huge dynamic range and nothing normalises it before
the sigmoid MLP. If the gate saturates, every gain pins near 0 or 1 according to
initialisation and stays there -- the block degenerates into a FIXED random band mask that
differs per seed. That would produce exactly what we measured: dehaze +0.42 at seed 0,
-0.42 at seed 2, mean -0.0001.

Tests, in order of decisiveness:
  1. saturation      -- what fraction of gains sit within 0.01 of the rails
  2. input-dependence -- does `a` move at all when the input changes? A frozen gate is a
                         constant, and a constant gate is not "frequency mining"
  3. dynamic range   -- spread of `power` entering the sigmoid, in decades
  4. modulation size -- ||y|| / ||x||, i.e. does the block do anything to the signal
  5. seed agreement  -- are seed 0 and seed 2 gain patterns related at all
"""
import glob, os, sys
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import numpy as np, torch, yaml
from PIL import Image
from src.models.student_v3 import build_student_v3
from src.models.decoder_freq_mining import DecoderFreqMiningGate

ARCH = yaml.safe_load(open("configs/train/b0v3_dfmg.yaml"))["arch"]


def load(ckpt):
    m = build_student_v3(ARCH)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    miss = m.load_state_dict(sd, strict=False)
    return m.cuda().eval(), len(miss.missing_keys), len(miss.unexpected_keys)


def crop(p, sigma=0.0, g=None):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    a = a[:128, :128]
    if a.shape[0] < 128 or a.shape[1] < 128:
        return None
    x = torch.from_numpy(a).permute(2, 0, 1)[None].cuda()
    if sigma:
        x = (x + sigma * torch.randn(x.shape, device="cuda", generator=g)).clamp(0, 1)
    return x


g = torch.Generator(device="cuda").manual_seed(0)
BSD = sorted(glob.glob("data/test/denoise/bsd68/*"))[:8]
CASES = [("clean", [(p, 0.0) for p in BSD]),
         ("noise25", [(p, 25 / 255) for p in BSD]),
         ("rain", [(p, 0.0) for p in sorted(glob.glob("data/test/derain/rain100L/input/*"))[:8]]),
         ("haze", [(p, 0.0) for p in sorted(glob.glob("data/test/dehaze/sots_clean/input/*"))[:8]])]

CKPTS = {}
for tag, pat in (("seed0", "runs/b0v3_dfmg/*/*/last.pth"),
                 ("seed2", "runs/b0v3_dfmg_s2/*/*/last.pth")):
    f = glob.glob(pat)
    if f:
        CKPTS[tag] = f[0]
print("  checkpoints: %s" % {k: v.split("/")[1] for k, v in CKPTS.items()})

store = {}
for tag, ck in CKPTS.items():
    m, nmiss, nunex = load(ck)
    gates = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, DecoderFreqMiningGate)]
    print("\n  === %s (%s)  missing=%d unexpected=%d  gates=%d"
          % (tag, os.path.basename(os.path.dirname(ck))[:34], nmiss, nunex, len(gates)))
    rec = {}
    for name, mod in gates:
        h = {}
        def hook(s, i, o, H=h):
            x = i[0]
            b = s.bank(x)
            p = torch.nn.functional.adaptive_avg_pool2d(b * b, 1)
            a = s.gate(s.excite(s.act(s.squeeze(p))))
            H["a"] = a.detach().float().flatten().cpu()
            H["p"] = p.detach().float().flatten().cpu()
            H["mod"] = ((o - x).norm() / (x.norm() + 1e-12)).item()
        mod.register_forward_hook(hook)
        rec[name] = h
    per_case = {}
    for cname, items in CASES:
        # the two gates sit at different decoder stages and have different channel
        # counts, so their gain vectors have different lengths -- keep them separate
        acc = {name: {"a": [], "p": [], "mod": []} for name in rec}
        lum = []
        for p_, sig in items:
            x = crop(p_, sig, g)
            if x is None:
                continue
            with torch.no_grad():
                m(x)
            for name, h in rec.items():
                if "a" in h:
                    acc[name]["a"].append(h["a"].numpy())
                    acc[name]["p"].append(h["p"].numpy())
                    acc[name]["mod"].append(h["mod"])
            lum.append(x.mean().item())
        gates_out = {}
        for name, d in acc.items():
            if not d["a"]:
                continue
            gates_out[name] = dict(A=np.stack(d["a"]), P=np.stack(d["p"]),
                                   mod=float(np.mean(d["mod"])))
        if not gates_out:
            continue
        per_case[cname] = dict(gates=gates_out, lum=float(np.mean(lum)))
        for name, gd in gates_out.items():
            A = gd["A"]
            sat = float(((A < 0.01) | (A > 0.99)).mean())
            print("    %-8s %-22s gains: mean %.4f sd %.4f | at rails %5.1f%% | "
                  "across-input sd %.2e | ||y||/||x|| %.4f"
                  % (cname, name.split(".")[-2][:22] if "." in name else name,
                     A.mean(), A.std(), 100 * sat, A.std(axis=0).mean(), gd["mod"]))
    if per_case:
        allP = np.concatenate([gd["P"].ravel() for v in per_case.values()
                               for gd in v["gates"].values()])
        pos = allP[allP > 0]
        print("    power entering the sigmoid: min %.3e  median %.3e  max %.3e  -> %.1f decades"
              % (pos.min(), np.median(pos), pos.max(), np.log10(pos.max() / pos.min())))
        store[tag] = per_case

if len(store) == 2:
    print("\n  === do the two seeds learn the same band preferences? ===")
    for cname in ("clean", "noise25", "rain", "haze"):
        if cname in store["seed0"] and cname in store["seed2"]:
            k = sorted(store["seed0"][cname]["gates"])[0]
            a0 = store["seed0"][cname]["gates"][k]["A"].mean(0)
            a2 = store["seed2"][cname]["gates"][k]["A"].mean(0)
            n = min(len(a0), len(a2))
            r = np.corrcoef(a0[:n], a2[:n])[0, 1]
            print("    %-8s corr(seed0 gains, seed2 gains) = %+.3f   means %.4f vs %.4f"
                  % (cname, r, a0.mean(), a2.mean()))
    print("\n  === are the gains just tracking brightness? ===")
    for tag in store:
        lu = [store[tag][c]["lum"] for c in store[tag]]
        gm = [np.mean([gd["A"].mean() for gd in store[tag][c]["gates"].values()])
              for c in store[tag]]
        if len(lu) > 2:
            print("    %s corr(mean gain, mean luminance) = %+.3f  over %d conditions"
                  % (tag, np.corrcoef(lu, gm)[0, 1], len(lu)))
