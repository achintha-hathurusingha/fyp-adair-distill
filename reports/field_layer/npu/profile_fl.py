"""INT8 on-device profile of FL-V0 (Galaxy S24, AI Hub, default account) at 256x256 and 1088x1920.
Untrained weights randomised so no branch is constant-folded; latency/placement only."""
import json, os, sys
from pathlib import Path
REPO = "/home/minura/fyp-adair-distill"; sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from src.train.train import build_config, build_model
from src.export.aihub import submit_and_profile

OUT = Path("reports/field_layer/npu")
h, w = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0)
m = build_model(build_config("FL-V1", 10, 2, 1e-3)).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.abs().sum() == 0 or "beta" in n or "gamma" in n:
            p.copy_(0.05 * torch.randn_like(p))
path = OUT / f"fl_v1_{h}x{w}.onnx"
torch.onnx.export(m, torch.rand(1, 3, h, w), str(path), opset_version=17, input_names=["x"], output_names=["y"])
r = submit_and_profile(str(path), f"fl-v1-{h}x{w}", "Samsung Galaxy S24", input_shape=(1, 3, h, w), calib_samples=4)
res = {"h": h, "w": w, "latency_ms": r.inference_latency_ms, "compute_units": r.compute_unit_breakdown,
       "npu_fallback_layers": r.npu_fallback_layers, "quantized": r.quantized, "error": r.error,
       "stage_failed": r.stage_failed, "job_urls": r.job_urls}
(OUT / f"device_fl_v1_{h}x{w}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
