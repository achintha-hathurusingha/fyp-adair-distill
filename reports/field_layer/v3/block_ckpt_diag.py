"""Trained-checkpoint diagnosis: FL-V2 (BGBlock body, 6k = final) vs S11-W24-KD (NAFBlock body, 90k) and
S11 at matched... (only 90k exists for S11 -> iteration-confounded; read with that caveat).
Per stage: residual-update ratio ||beta*branch|| / ||x|| for mixer and FFN, and for BGBlock the fraction of
saturated sigmoid gates (s < .02 or > .98) and mean sigma'(.) (gradient pass-through of the gate).
-> block_ckpt_diag.json"""
from __future__ import annotations

import json, sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.train.train import build_model  # noqa: E402
from src.models.fieldlayer import BGBlock  # noqa: E402
from src.models.nafnet import NAFBlock  # noqa: E402
from block_proxy import load_data, make_test  # noqa: E402

torch.set_num_threads(2)
CK = {"FL-V2@6k": REPO / "runs/1p5b/FL-V2/FL-V2_seed0_20260929_093001/last.pth",
      "S11@90k": REPO / "runs/s11_w24_kd/S11-W24-KD/S11-W24-KD_seed0_20260904_010017/last.pth"}


def stage_of(name):
    for k in ("encoders.", "middle_blks", "decoders."):
        if k in name:
            parts = name.split(".")
            i = parts.index(k.rstrip(".")) if k.endswith(".") else None
            return (k.rstrip(".") + (parts[i + 1] if i is not None else ""))
    return None


def main():
    data = load_data(n_dn=4)
    (xdn, _), (xdr, _) = make_test(data[2], data[3])
    out = {}
    for tag, p in CK.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = build_model(ck["config"]).eval()
        sd = ck.get("ema") or ck["model"]
        if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd): sd = {k[7:]: v for k, v in sd.items()}
        missing = m.load_state_dict(sd, strict=False)
        acc = defaultdict(lambda: defaultdict(list))
        hooks = []
        for name, mod in m.named_modules():
            st = stage_of(name)
            if st is None or not isinstance(mod, (BGBlock, NAFBlock)):
                continue
            if "f_blocks" in name: continue

            def hook(mod, inp, outp, st=st):
                x = inp[0]
                if isinstance(mod, BGBlock):
                    n = mod.norm1(x)
                    s1 = torch.sigmoid(mod.g(n))
                    y = x + mod.beta * mod.o(mod.dw(mod.v(n)) * s1)
                    z = mod.norm2(y); s2 = torch.sigmoid(mod.fg(z))
                    for s in (s1, s2):
                        acc[st]["gate_sat"].append(float(((s < .02) | (s > .98)).float().mean()))
                        acc[st]["gate_dsig"].append(float((s * (1 - s)).mean() / 0.25))
                else:
                    y = x + mod.beta * mod.conv3(mod.sca(mod.sg(mod.conv2(mod.conv1(mod.norm1(x))))) *
                                                 mod.sg(mod.conv2(mod.conv1(mod.norm1(x)))))
                acc[st]["mix_update"].append(float((y - x).norm() / x.norm()))
                acc[st]["ffn_update"].append(float((outp - y).norm() / y.norm()))
                acc[st]["x_rms"].append(float(x.pow(2).mean().sqrt()))
            hooks.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            for x in (xdn[:4], xdr[:4]):
                m(x)
        for h in hooks: h.remove()
        out[tag] = {"iteration": ck.get("iteration"), "missing_keys": len(missing.missing_keys),
                    "stages": {st: {k: round(sum(v) / len(v), 4) for k, v in d.items()} for st, d in acc.items()}}
        print(tag, json.dumps(out[tag], indent=0))
    (HERE / "block_ckpt_diag.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
