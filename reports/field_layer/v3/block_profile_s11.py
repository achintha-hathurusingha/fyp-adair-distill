"""Control: the deployed S11-W24-KD ONNX (runs/npu_bench_s11/S11-W24-KD_256.onnx) re-profiled with the SAME client and
runtime as block_profile.py, so HSB and S11 are compared on one pipeline. -> device_block_s11_control.json"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; sys.path.insert(0, str(REPO)); os.chdir(REPO)
from src.export.aihub import submit_and_profile
OPTS = os.environ.get("COMPILE_OPTS", "--target_runtime qnn_dlc")
r = submit_and_profile("runs/npu_bench_s11/S11-W24-KD_256.onnx", "s11-control-256", "Samsung Galaxy S24",
                       input_shape=(1, 3, 256, 256), calib_samples=4, compile_options=OPTS)
res = {"model": "S11-W24-KD (deployed ONNX)", "compile_options": OPTS, "latency_ms": r.inference_latency_ms,
       "compute_units": r.compute_unit_breakdown, "npu_fallback_layers": r.npu_fallback_layers, "error": r.error,
       "stage_failed": r.stage_failed, "job_urls": r.job_urls}
(HERE / "device_block_s11_control.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
