"""INT8 on-device profile (Samsung Galaxy S24, AI Hub) of FOLD-Net or the S11 reference, pattern of
reports/field_layer/npu/profile_fl.py. Zero-init params randomised (latency/placement only, not accuracy).
usage: python reports/field_layer/v3/arch_profile.py H W {fold-haar|fold-naf|s11}  -> device_arch_<model>_<H>x<W>.json"""
import json, os, sys
from pathlib import Path
REPO = "/home/minura/fyp-adair-distill"; sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/reports/field_layer/v3"); os.chdir(REPO)
import torch
from src.export.aihub import submit_and_profile
from arch_export import build, export
torch.set_num_threads(8)
OUT = Path(REPO) / "reports/field_layer/v3"
h, w, which = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
if which.startswith("fold-"):
    m = build(which.split("-", 1)[1])
else:
    from src.train.train import build_config, build_model
    torch.manual_seed(0)
    m = build_model(build_config("S11-W24-KD", 10, 2, 1e-3)).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.abs().sum() == 0 or n.endswith(("beta", "gamma")):
                p.copy_(0.05 * torch.randn_like(p))
path = OUT / f"dev_{which}_{h}x{w}.onnx"
ops = export(m, h, w, path)
OPTS = os.environ.get("COMPILE_OPTS", "")   # "" = TFLite runtime (FL-V0/V1 pipeline); S11 4.84 ms = QNN -> use "--target_runtime qnn_dlc"
r = submit_and_profile(str(path), f"fold-v3-{which}-{h}x{w}", "Samsung Galaxy S24", input_shape=(1, 3, h, w), calib_samples=4,
                       compile_options=OPTS)
res = {"model": which, "compile_options": OPTS or "(default: TFLite runtime)", "h": h, "w": w, "params": sum(p.numel() for p in m.parameters()), "onnx_nodes": sum(ops.values()),
       "latency_ms": r.inference_latency_ms, "compute_units": r.compute_unit_breakdown,
       "npu_fallback_layers": r.npu_fallback_layers, "quantized": r.quantized, "error": r.error,
       "stage_failed": r.stage_failed, "job_urls": r.job_urls}
(OUT / f"device_arch_{which}_{h}x{w}{'_qnn' if 'qnn' in OPTS else ''}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
