"""NPU operation check for MAG-Net vs matched NAFNet references.

  python probe.py static            # ONNX export + op-type histogram diff (CPU, no network)
  python probe.py device CASE       # INT8 quantize -> compile -> profile on Galaxy S24 (AI Hub)

Cases (all width 24, enc [2,2,4,8], middle 12, dec [2,2,2,2], input 1x3x256x256, the S11 skeleton):
  nafnet_ln      NAFNet, LayerNorm2d everywhere            (reference)
  nafnet_affine  NAFNet, affine-only norms (norm-free)     (the variant that diverged in F6)
  magnet_free    MAG-Net, no normalisation                 (the proposal)
  magnet_ln      MAG-Net + LayerNorm2d                     (isolates block cost from norm cost)
"""
import json, os, sys
from collections import Counter
from pathlib import Path

REPO = "/home/minura/fyp-adair-distill"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, REPO); sys.path.insert(0, str(HERE)); os.chdir(REPO)
import onnx
import torch

from magnet import MAGNet
from src.models.nafnet import NAFNet
from src.models.norms import LayerNorm2d

OUT = HERE / "onnx"
CAUTION = {"ReduceMean", "Sqrt", "Pow", "Div", "DepthToSpace", "Slice"}
ALLOWED = {"Conv", "ReduceMean", "Add", "Mul", "Sub", "Relu", "Sigmoid", "Clip", "MaxPool",
           "AveragePool", "Split", "Concat", "Resize", "GlobalAveragePool",
           "Reshape", "Transpose", "DepthToSpace"}      # gate ALLOWED + verified-historical
GEOM = dict(width=24, enc=(2, 2, 4, 8), middle=12, dec=(2, 2, 2, 2))


def build(case):
    torch.manual_seed(0)
    if case == "nafnet_ln":
        return NAFNet(width=24, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12,
                      dec_blk_nums=[2, 2, 2, 2], norm_type="layernorm2d")
    if case == "nafnet_affine":
        return NAFNet(width=24, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12,
                      dec_blk_nums=[2, 2, 2, 2], norm_type="affine")
    if case == "magnet_free":
        return MAGNet(**GEOM).to_deploy()
    if case == "magnet_ln":
        return MAGNet(**GEOM, norm=LayerNorm2d).to_deploy()
    raise ValueError(case)


def randomise(m):
    """Non-trivial weights so no branch is constant-folded away (zero-init gates would be)."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 1 and ("beta" in n or "gamma" in n or p.abs().sum() == 0):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    return m


def export(case):
    OUT.mkdir(parents=True, exist_ok=True)
    m = randomise(build(case)).eval()
    path = OUT / f"{case}.onnx"
    torch.onnx.export(m, torch.rand(1, 3, 256, 256), str(path), opset_version=17,
                      input_names=["x"], output_names=["y"], do_constant_folding=True)
    return m, path


def hist(path):
    return Counter(n.op_type for n in onnx.load(str(path)).graph.node)


def static():
    rows = {}
    for case in ["nafnet_ln", "nafnet_affine", "magnet_free", "magnet_ln"]:
        m, p = export(case)
        h = hist(p)
        params = sum(t.numel() for t in m.parameters())
        rows[case] = {"params": params, "nodes": sum(h.values()), "hist": dict(sorted(h.items())),
                      "caution_ops": sum(v for k, v in h.items() if k in CAUTION),
                      "unknown_types": sorted(k for k in h if k not in ALLOWED)}
        print(f"{case:14s} params {params:>11,d}  nodes {rows[case]['nodes']:5d}  "
              f"caution {rows[case]['caution_ops']:4d}  unknown {rows[case]['unknown_types']}")
    ref = set(rows["nafnet_ln"]["hist"])
    for case, r in rows.items():
        new = sorted(set(r["hist"]) - ref)
        print(f"  {case:14s} new op types vs nafnet_ln: {new or 'none'}   hist {r['hist']}")
    (HERE / "static.json").write_text(json.dumps(rows, indent=1))


def device(case):
    from src.export.aihub import submit_and_profile
    _, p = export(case)
    r = submit_and_profile(str(p), f"magprobe-{case}", "Samsung Galaxy S24",
                           input_shape=(1, 3, 256, 256), calib_samples=8)
    bd = r.compute_unit_breakdown or {}
    res = {"case": case, "latency_ms": r.inference_latency_ms, "compute_units": bd,
           "npu_fallback_layers": r.npu_fallback_layers, "quantized": r.quantized,
           "error": r.error, "stage_failed": r.stage_failed, "job_urls": r.job_urls}
    (HERE / f"device_{case}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    static() if sys.argv[1] == "static" else device(sys.argv[2])
