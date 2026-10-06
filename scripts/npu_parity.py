"""Export a checkpoint (EMA) to the ONNX that scripts/npu_bench.py submits, and verify it numerically against PyTorch
with onnxruntime on real scored crops (one per task). Refuses to keep an ONNX whose max |diff| > 1e-3.
    python scripts/npu_parity.py LABEL CKPT [WEIGHTS]"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.export.to_onnx import export_onnx
from src.train.train import build_model
label, ckpt = sys.argv[1], sys.argv[2]; which = sys.argv[3] if len(sys.argv) > 3 else "ema"
out = Path("runs/npu_bench") / label; out.mkdir(parents=True, exist_ok=True); onnx_path = out / f"{label}_256.onnx"
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
m = build_model(ck["config"]); m.load_state_dict(ck[which]); m.eval()
export_onnx(m, onnx_path, (1, 3, 256, 256))
z = np.load("runs/npu_bench_s11/crops.npz", allow_pickle=True)
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name
rep = {"label": label, "ckpt": ckpt, "weights": which, "iteration": ck.get("iteration"),
       "params": sum(p.numel() for p in m.parameters()), "parity": {}}
for t in ("denoise", "derain", "dehaze"):
    x = z[f"{t}_deg"][:1]
    with torch.no_grad(): y = m(torch.from_numpy(x)).numpy()
    yo = sess.run(None, {iname: x})[0]
    rep["parity"][t] = {"max_abs": float(np.abs(y - yo).max()), "rel_l2": float(np.linalg.norm(y - yo) / np.linalg.norm(y))}
ok = all(v["max_abs"] < 1e-3 for v in rep["parity"].values())
rep["ok"] = ok; (out / "parity.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep))
if not ok:
    onnx_path.unlink(); raise SystemExit("PARITY FAILED: ONNX removed")
