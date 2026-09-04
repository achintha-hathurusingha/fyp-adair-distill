"""Deployability comparison across published all-in-one restoration models.

Answers a question published papers essentially never report: can this model
run on a mobile NPU at all, and how fast? PSNR tables say nothing about this.

Models (paper-default configs, priority order):
    adair       AdaIR teacher (third_party/AdaIR)              -- prior work says FAILS to export
    restormer   Restormer (third_party/Restormer)               -- MDTA transposed attention
    promptir    PromptIR (third_party/PromptIR, decoder=True)   -- prompt-conditioned, all-in-one
    airnet      AirNet (third_party/AirNet)                     -- DCN-based restorer, 7.6M
    nafnet      NAFNet-width32 (src/models/nafnet.py)           -- positive control, must succeed

Pipeline, per model:
    a) instantiate at paper defaults -> param count
    b) export to ONNX (1,3,256,256) via src.export.to_onnx.export_onnx
    c) if (b) succeeds: static op-coverage gate (src/export/op_coverage.py)
    d) if (c) is clean on QNN: submit AI Hub INT8 quantize->compile->profile
       on "Samsung Galaxy S24 (Family)", exactly the recipe in
       scripts/npu_bench_s11.py / scripts/submit_fix_latency.py.

Each model's build+export+coverage step runs in ITS OWN subprocess. Reason:
Restormer, PromptIR and AirNet each ship a top-level package literally named
`net` (net/model.py, net/encoder.py, ...) — importing two of them into one
process collides in sys.modules. Isolating per-model side-steps that cleanly
and also means one model's crash can never take down the whole sweep.

Nothing here touches the GPU, kills any process, or writes under
runs/npu_bench_s11/. Export and op-coverage are CPU-only; AI Hub jobs run on
Qualcomm's cloud device farm, not the local GPU.

Usage:
    python -m scripts.npu_compare_papers stage1     # build/export/coverage, all models
    python -m scripts.npu_compare_papers submit     # AI Hub jobs for models that passed stage1
    python -m scripts.npu_compare_papers collect    # harvest AI Hub job results
    python -m scripts.npu_compare_papers report     # render the markdown table

State is persisted to reports/npu_compare_papers.json after every step, so any
stage can be re-run and will skip work already recorded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = REPO_ROOT / "reports" / "npu_compare_papers.json"
ONNX_DIR = REPO_ROOT / "runs" / "export_compare_papers"
SHAPE = (1, 3, 256, 256)
DEVICE_NAME = "Samsung Galaxy S24 (Family)"
COMPILE_OPTS = "--target_runtime qnn_context_binary"

# ---------------------------------------------------------------------------
# Per-model worker snippets. Each is a self-contained script run via
# `python -c` with only the ONE extra sys.path entry it needs, so `net.*`
# packages from different repos never collide.
# ---------------------------------------------------------------------------

_HARNESS_HEAD = """
import sys, json, traceback
sys.path.insert(0, {repo!r})
result = {{"name": {name!r}}}
try:
{build}
    model = model.eval()
    result["params"] = int(sum(p.numel() for p in model.parameters()))
except Exception as e:
    result["build_error"] = f"{{type(e).__name__}}: {{str(e)[:300]}}"
    print("RESULT_JSON:" + json.dumps(result)); sys.exit(0)

from src.export.to_onnx import export_onnx
out_path = {out!r}
try:
    export_onnx(model, out_path, {shape!r})
    result["export_ok"] = True
except Exception as e:
    result["export_ok"] = False
    result["export_error"] = f"{{type(e).__name__}}: {{str(e)[:300]}}"
    print("RESULT_JSON:" + json.dumps(result)); sys.exit(0)

from src.export.op_coverage import coverage_table
headers, rows, risks = coverage_table(out_path)
result["op_histogram"] = {{r[0]: int(r[1]) for r in rows}}
result["risks"] = {{b: {{k: v for k, v in r.items() if v}} for b, r in risks.items()}}
print("RESULT_JSON:" + json.dumps(result))
"""

MODELS = {
    "adair": dict(
        extra_path=str(REPO_ROOT / "third_party" / "AdaIR"),
        build="    from net.model import AdaIR\n    model = AdaIR(decoder=True)\n",
        note="teacher; prior work (probe_adair_export.py, F7) found this fails to export",
    ),
    "restormer": dict(
        extra_path=str(REPO_ROOT / "third_party" / "Restormer" / "basicsr" / "models" / "archs"),
        build="    from restormer_arch import Restormer\n    model = Restormer()\n",
        note="paper default: dim=48, num_blocks=[4,6,6,8], heads=[1,2,4,8] "
             "(identical across every task .yml in the official repo)",
    ),
    "promptir": dict(
        extra_path=str(REPO_ROOT / "third_party" / "PromptIR"),
        build="    from net.model import PromptIR\n    model = PromptIR(decoder=True)\n",
        note="decoder=True is the all-in-one config used by the paper's own "
             "train.py/test.py/demo.py (enables the PromptGenBlocks)",
    ),
    "airnet": dict(
        extra_path=str(REPO_ROOT / "third_party" / "AirNet"),
        build="    from net.model import AirNet\n"
              "    import types\n"
              "    opt = types.SimpleNamespace(batch_size=5, patch_size=128, encoder_dim=256)\n"
              "    model = AirNet(opt)\n",
        note="restorer (DGRN) uses modulated deformable conv via mmcv.ops",
    ),
    "nafnet": dict(
        extra_path=str(REPO_ROOT),
        build="    from src.models.nafnet import build_nafnet\n"
              "    from src.utils.config import load_yaml\n"
              "    cfg = load_yaml(str({cfg!r}))\n"
              "    model = build_nafnet(cfg)\n".format(
                  cfg=str(REPO_ROOT / "configs" / "model" / "nafnet_w32.yaml")),
        note="official NAFNet-width32 config (enc[2,2,4,8], mid 12, dec[2,2,2,2]); "
             "positive control -- our own backbone family, must succeed",
    ),
}


def _load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True))


def stage1() -> None:
    """Instantiate + export + op-coverage, one isolated subprocess per model."""
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_state()

    for name, spec in MODELS.items():
        if name in state and "build_error" not in state[name] and "export_error" not in state[name]:
            print(f"[stage1] skip {name} (already recorded, clean)")
            continue
        out_path = str(ONNX_DIR / f"{name}.onnx")
        code = _HARNESS_HEAD.format(
            repo=str(REPO_ROOT), name=name, build=spec["build"],
            out=out_path, shape=SHAPE,
        )
        env_path = spec["extra_path"]
        code = code.replace(
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\nsys.path.insert(0, {env_path!r})",
        )
        print(f"\n[stage1] === {name} ===")
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=600,
        )
        result = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                result = json.loads(line[len("RESULT_JSON:"):])
        if result is None:
            result = {
                "name": name,
                "build_error": "harness crashed before emitting RESULT_JSON "
                               f"(exit {proc.returncode})",
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-1000:],
            }
        result["onnx_path"] = out_path
        result["note"] = spec["note"]
        state[name] = result
        _save_state(state)
        if "build_error" in result:
            print(f"  build FAILED: {result['build_error']}")
        elif not result.get("export_ok"):
            print(f"  params={result.get('params')}  export FAILED: {result.get('export_error')}")
        else:
            print(f"  params={result['params']:,}  export OK  "
                  f"ops={sum(result['op_histogram'].values())}  "
                  f"qnn_risk={result['risks'].get('qnn')}")
    print(f"\n[stage1] state written to {STATE_PATH}")


def _clean_on_qnn(result: dict) -> bool:
    if not result.get("export_ok"):
        return False
    risk = result.get("risks", {}).get("qnn", {})
    return not risk.get("UNKNOWN") and not risk.get("CAUTION")


def submit() -> None:
    """Submit AI Hub INT8 quantize->compile->profile for every clean-passing model."""
    import onnx
    import qai_hub as hub

    from src.export.aihub import make_calibration_data

    state = _load_state()
    for name, result in state.items():
        if not result.get("export_ok"):
            continue
        # NOTE: gated on export success only, not static op-coverage cleanliness.
        # op_coverage.py's curated tables were built for this project's own
        # conv-only architectures (NAFNet family) and do not list mainstream
        # transformer ops (MatMul, Softmax, Erf, LayerNorm reductions) at all --
        # "UNKNOWN" there means "not in our curated list", not "proven
        # unsupported". Per src/export/aihub.py's own stated philosophy, a real
        # AI Hub quantize/compile is the ground truth that supersedes the
        # static table, so every model that exports gets a real submission.
        jobs = result.setdefault("aihub", {})
        onnx_path = result["onnx_path"]
        input_name = onnx.load(onnx_path).graph.input[0].name

        if "quantize" not in jobs:
            j = hub.submit_quantize_job(
                model=onnx_path,
                calibration_data=make_calibration_data(input_name, SHAPE, 8, 0),
                weights_dtype=hub.QuantizeDtype.INT8,
                activations_dtype=hub.QuantizeDtype.INT8,
                name=f"{name}-quantize")
            jobs["quantize"] = j.job_id
            _save_state(state)
            print(f"[submit] {name} quantize={j.job_id}")

        q = hub.get_job(jobs["quantize"])
        print(f"[submit] {name} waiting on quantize...")
        if not q.wait().success:
            jobs["error"] = "quantize failed: " + q.url
            _save_state(state)
            print(f"[submit] {name} quantize FAILED -- {q.url}")
            continue

        if "compile" not in jobs:
            c = hub.submit_compile_job(
                model=q.get_target_model(), device=hub.Device(DEVICE_NAME),
                options=COMPILE_OPTS, name=f"{name}-compile")
            jobs["compile"] = c.job_id
            _save_state(state)
            print(f"[submit] {name} compile={c.job_id} (submitted, not waiting -- can take 20+ min)")

    print(f"\n[submit] job ids persisted to {STATE_PATH}")


def collect() -> None:
    """Harvest compile + profile results for every model with a pending job."""
    import qai_hub as hub

    from src.export.aihub import _extract_latency_ms

    state = _load_state()
    for name, result in state.items():
        jobs = result.get("aihub")
        if not jobs or "compile" not in jobs or jobs.get("error"):
            continue
        cjob = hub.get_job(jobs["compile"])
        status = cjob.get_status()
        if not status.success:
            if status.finished:
                jobs["error"] = f"compile failed: {cjob.url}"
                _save_state(state)
                print(f"[collect] {name}: compile FAILED -- {cjob.url}")
            else:
                print(f"[collect] {name}: compile still running -- {cjob.url}")
            continue
        if "profile" not in jobs:
            p = hub.submit_profile_job(
                model=cjob.get_target_model(), device=hub.Device(DEVICE_NAME),
                name=f"{name}-profile")
            jobs["profile"] = p.job_id
            _save_state(state)
            print(f"[collect] {name} profile={p.job_id}")
        pjob = hub.get_job(jobs["profile"])
        pstatus = pjob.get_status()
        if pstatus.success:
            prof = pjob.download_profile()
            jobs["latency_ms"] = _extract_latency_ms(prof)
            _save_state(state)
            print(f"[collect] {name}: {jobs['latency_ms']:.3f} ms")
        elif pstatus.finished:
            jobs["error"] = f"profile failed: {pjob.url}"
            _save_state(state)
            print(f"[collect] {name}: profile FAILED -- {pjob.url}")
        else:
            print(f"[collect] {name}: profile still running -- {pjob.url}")


def report() -> None:
    state = _load_state()
    print(f"{'model':<12}{'params':>12}  {'export':<8}  {'qnn verdict':<14}  latency")
    for name, r in state.items():
        params = f"{r['params']:,}" if "params" in r else "n/a"
        exp = "OK" if r.get("export_ok") else "FAIL"
        qnn = "n/a"
        if r.get("export_ok"):
            risk = r.get("risks", {}).get("qnn", {})
            qnn = "clean" if not risk.get("UNKNOWN") and not risk.get("CAUTION") else str(risk)
        lat = r.get("aihub", {}).get("latency_ms", "job pending" if r.get("aihub") else "-")
        print(f"{name:<12}{params:>12}  {exp:<8}  {qnn:<14}  {lat}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stage1", "submit", "collect", "report"])
    a = ap.parse_args()
    {"stage1": stage1, "submit": submit, "collect": collect, "report": report}[a.stage]()
