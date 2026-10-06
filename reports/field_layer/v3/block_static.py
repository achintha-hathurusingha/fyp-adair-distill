"""CPU checks for HaarShrinkBlock: (1) scale/stability test, (2) static ONNX export + op histogram,
(3) params per stage vs the StudentV3 NAFBlock body.   -> block_static.json
python reports/field_layer/v3/block_static.py"""
from __future__ import annotations

import collections, json, sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from block import HaarShrinkBlock, HaarUNet, drop_in_body  # noqa: E402
from src.models.nafnet import NAFBlock  # noqa: E402
from src.models.fieldlayer import BGBlock  # noqa: E402

torch.set_num_threads(2)
FORBIDDEN = {"MatMul", "Softmax", "Gather", "GatherElements", "ScatterND", "If", "Loop", "NonZero", "Where",
             "Equal", "ConstantOfShape", "DFT", "Div", "Sqrt", "Pow", "ReduceMean", "ReduceL2",
             "LayerNormalization", "Expand", "Range", "TopK", "ArgMax"}


def randomise(m: nn.Module, s: float = 0.1, seed: int = 0):
    """Give every zero-initialised factor a non-zero value (as after training) so nothing is trivially identity."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.abs().sum() == 0 or n.endswith("beta") or n.endswith("gamma"):
                p.copy_(s * torch.randn(p.shape, generator=g))
    return m


def scale_test(depth=36, c=32):
    """Stack `depth` blocks (random, trained-like non-zero residual scales), feed x * s. Report ||f(sx)||/||sx||
    and the per-block branch gain at depth 1. Norms WITHOUT clip / LN expose the block's intrinsic degree."""
    torch.manual_seed(0)
    x0 = torch.randn(1, c, 32, 32)
    arms = {
        "NAF_affine": lambda: NAFBlock(c, norm_type="affine"),
        "NAF_affine_clip8": lambda: NAFBlock(c, norm_type="affine_clamp", clamp_bound=8.0),
        "BG_affine": lambda: BGBlock(c, norm_type="affine"),
        "HSB_affine": lambda: HaarShrinkBlock(c, 0, norm="affine"),
        "HSB_affine_clip8": lambda: HaarShrinkBlock(c, 0, norm="free"),
        "HSB_s11_level1_LN": lambda: HaarShrinkBlock(c, 1),
    }
    out = {}
    for name, mk in arms.items():
        stack = nn.Sequential(*[randomise(mk(), seed=i) for i in range(depth)]).eval()
        one = stack[0]
        row = {}
        with torch.no_grad():
            for s in (1.0, 10.0, 100.0):
                x = x0 * s
                y1 = one(x)
                y = stack(x)
                row[f"x{int(s)}"] = {
                    "block1_branch_gain": float((y1 - x).norm() / x.norm()),
                    "stack_out_over_in": float(y.norm() / x.norm()) if torch.isfinite(y).all() else "nonfinite",
                    "stack_absmax": float(y.abs().max()) if torch.isfinite(y).all() else "nonfinite"}
        out[name] = row
    return out


def export_and_histogram(width=24, hw=256, alternate_shift=False):
    torch.manual_seed(0)
    m = randomise(HaarUNet(width=width, alternate_shift=alternate_shift), s=0.05).eval()
    tag = f"hsb_w{width}{'_shift' if alternate_shift else ''}_{hw}"
    path = HERE / f"{tag}.onnx"
    torch.onnx.export(m, torch.rand(1, 3, hw, hw), str(path), opset_version=17, input_names=["x"],
                      output_names=["y"], dynamo=False) if "dynamo" in torch.onnx.export.__code__.co_varnames else \
        torch.onnx.export(m, torch.rand(1, 3, hw, hw), str(path), opset_version=17, input_names=["x"], output_names=["y"])
    import onnx
    g = onnx.load(str(path)).graph
    hist = collections.Counter(n.op_type for n in g.node)
    return {"onnx": path.name, "params": sum(p.numel() for p in m.parameters()), "nodes": len(g.node),
            "op_hist": dict(hist.most_common()), "forbidden_present": sorted(set(hist) & FORBIDDEN)}


if __name__ == "__main__":
    res = {"scale_test": scale_test(), "onnx": [export_and_histogram(), export_and_histogram(alternate_shift=True)],
           "params_vs_studentv3_body": drop_in_body()}
    (HERE / "block_static.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "params_vs_studentv3_body"}, indent=1))
    print(json.dumps(res["params_vs_studentv3_body"]["total"]))
