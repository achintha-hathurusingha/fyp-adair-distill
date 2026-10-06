"""INT8 on-device profile (Samsung Galaxy S24, AI Hub) of the plain w24 U-Net skeleton [2,2,4,8]/12/[2,2,2,2]
built from HaarShrinkBlock (reports/field_layer/v3/block.py), direct output head (no field/layer head: that is
Agent B's part). Zero-init factors randomised so nothing constant-folds; latency/placement only.
usage: python block_profile.py TAG [h w] [key=value ...]   -> device_block_TAG.json"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE)); os.chdir(REPO)
import torch  # noqa: E402
from block import HaarUNet  # noqa: E402
from block_static import randomise  # noqa: E402
from src.export.aihub import submit_and_profile  # noqa: E402

torch.set_num_threads(2)
tag = sys.argv[1]
rest = sys.argv[2:]
h, w = (int(rest[0]), int(rest[1])) if len(rest) >= 2 and rest[0].isdigit() else (256, 256)
kw = {}
for a in rest:
    if "=" in a:
        k, v = a.split("=", 1)
        kw[k] = {"True": True, "False": False}.get(v, v if not v.replace(".", "").isdigit() else float(v) if "." in v else int(v))
torch.manual_seed(0)
m = randomise(HaarUNet(width=24, **kw), s=0.05).eval()
path = HERE / f"device_block_{tag}_{h}x{w}.onnx"
torch.onnx.export(m, torch.rand(1, 3, h, w), str(path), opset_version=17, input_names=["x"], output_names=["y"])
OPTS = os.environ.get("COMPILE_OPTS", "--target_runtime qnn_dlc")   # S11 4.84 ms used qnn_context_binary (no longer accepted by this client)
r = submit_and_profile(str(path), f"hsb-{tag}-{h}x{w}", "Samsung Galaxy S24", input_shape=(1, 3, h, w), calib_samples=4,
                       compile_options=OPTS)
res = {"tag": tag, "kw": kw, "compile_options": OPTS, "h": h, "w": w, "params": sum(p.numel() for p in m.parameters()),
       "latency_ms": r.inference_latency_ms, "compute_units": r.compute_unit_breakdown,
       "npu_fallback_layers": r.npu_fallback_layers, "quantized": r.quantized, "error": r.error,
       "stage_failed": r.stage_failed, "job_urls": r.job_urls}
(HERE / f"device_block_{tag}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
