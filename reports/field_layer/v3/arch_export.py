"""Static ONNX export (opset 17) of FOLD-Net + op histogram + forbidden-op check + params per component.
usage: python reports/field_layer/v3/arch_export.py H W [block] [tag]   -> reports/field_layer/v3/arch_ops_<tag>_<H>x<W>.json"""
import collections, json, os, sys
REPO = "/home/minura/fyp-adair-distill"; sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/reports/field_layer/v3"); os.chdir(REPO)
import onnx, torch
from arch import FOLDNet, param_breakdown
torch.set_num_threads(8)
FORBIDDEN = {"MatMul", "Softmax", "Gather", "GatherND", "GatherElements", "If", "Loop", "Where", "DFT", "NonZero",
             "TopK", "ArgMax", "ArgMin", "ReduceMin", "Neg", "Div", "Sqrt", "Pow", "Expand", "ConstantOfShape", "Equal",
             "GridSample", "Einsum", "Shape", "Range"}
CAUTION = {"ReduceMean", "ReduceMax", "ReduceSum", "Abs", "GlobalMaxPool", "Exp", "Log", "Erf", "Tanh"}


def build(block="auto", seed=0, **kw):
    torch.manual_seed(seed)
    m = FOLDNet(block=block, **kw).eval()
    with torch.no_grad():   # randomise zero-init params so no branch is constant-folded (latency/placement only)
        for n, p in m.named_parameters():
            if p.abs().sum() == 0 or n.endswith(("beta", "gamma")):
                p.copy_(0.05 * torch.randn_like(p))
    return m


def export(m, h, w, path):
    torch.onnx.export(m, torch.rand(1, 3, h, w), str(path), opset_version=17, input_names=["x"], output_names=["y"],
                      dynamo=False) if "dynamo" in torch.onnx.export.__code__.co_varnames else \
        torch.onnx.export(m, torch.rand(1, 3, h, w), str(path), opset_version=17, input_names=["x"], output_names=["y"])
    g = onnx.load(str(path)).graph
    hist = collections.Counter(n.op_type for n in g.node)
    return dict(sorted(hist.items(), key=lambda t: -t[1]))


if __name__ == "__main__":
    h, w = int(sys.argv[1]), int(sys.argv[2])
    block = sys.argv[3] if len(sys.argv) > 3 else "auto"
    tag = sys.argv[4] if len(sys.argv) > 4 else block
    m = build(block)
    path = f"{REPO}/reports/field_layer/v3/fold_{tag}_{h}x{w}.onnx"
    hist = export(m, h, w, path)
    res = {"h": h, "w": w, "block": block, "params": param_breakdown(m), "nodes": sum(hist.values()), "ops": hist,
           "forbidden": {k: v for k, v in hist.items() if k in FORBIDDEN},
           "caution": {k: v for k, v in hist.items() if k in CAUTION}, "onnx": path}
    json.dump(res, open(f"{REPO}/reports/field_layer/v3/arch_ops_{tag}_{h}x{w}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "onnx"}, indent=0))
