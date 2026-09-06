"""Deployability audit: can each published all-in-one restorer reach a mobile NPU?

Companion to scripts/sots_overlap_audit.py. That script asked whether the TEN
released all-in-one checkpoints we could obtain have contaminated SOTS numbers;
this one asks whether the same ten architectures can be exported, quantised and
run on a Qualcomm Hexagon NPU at all. Same ten methods, two audits.

Protocol, per method
--------------------
1. Build the model from its OWN vendored repo code and load its OWN released
   checkpoint with strict=True. The builders are imported from
   scripts.sots_overlap_audit -- the exact code that already loaded these exact
   checkpoints -- so nothing about the architecture or the weights is re-decided
   here. Builders that return a *callable* (AirNet, DFPIR, StarIR) are unwrapped
   to the nn.Module they close over and re-wrapped in a thin nn.Module whose
   forward is character-for-character the same call. No layer is added, removed
   or altered.
2. Export to ONNX at a fixed (1,3,256,256), opset 17, via
   src.export.to_onnx.export_onnx -- the same entry point the S11 benchmark uses.
3. If that fails, the failure is pushed on: opset 20 with the TorchScript
   tracer, then the dynamo exporter at opset 18 and 20. A blocker that survives
   all four is a property of the architecture, not of one exporter. This is the
   ladder that made the AdaIR finding defensible (scripts/probe_adair_export.py).
4. If it exports: static op coverage (src/export/op_coverage.py), then a real
   Qualcomm AI Hub INT8 quantize -> compile -> profile on
   "Samsung Galaxy S24 (Family)", the recipe in scripts/npu_bench_s11.py.
5. The profile is read for the LAYER-WISE COMPUTE UNIT SPLIT, not just latency.
   A compile can succeed while layers fall back to CPU/GPU; latency alone hides
   that, so every profiled row reports NPU / GPU / CPU layer counts.

Each method runs in its OWN subprocess: AdaIR, PromptIR, AirNet, HOGformer,
DFPIR, StarIR and BioIR every one ship a top-level package literally named
`net`, so two of them cannot coexist in one interpreter.

Nothing here touches the GPU (CUDA_VISIBLE_DEVICES is emptied in every worker),
kills a process, or writes into a training run directory.

    python scripts/export_audit_ten.py stage1            # build+export+coverage
    python scripts/export_audit_ten.py stage1 --only BioIR
    python scripts/export_audit_ten.py submit            # AI Hub quantize->compile
    python scripts/export_audit_ten.py collect           # profile + compute units
    python scripts/export_audit_ten.py report
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = REPO_ROOT / "reports" / "export_audit_ten.json"
ONNX_DIR = REPO_ROOT / "runs" / "export_audit_ten"
SHAPE = (1, 3, 256, 256)
DEVICE_NAME = "Samsung Galaxy S24 (Family)"
COMPILE_OPTS = "--target_runtime qnn_context_binary"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# venue + one-line note per method. The ten are exactly the ten rows of
# reports/sots_overlap_audit.json (its _meta.n_methods == 10).
META = {
    "AdaIR":     ("ICLR 2025",    "teacher; established FAIL, carried forward"),
    "PromptIR":  ("NeurIPS 2023", "established PASS, carried forward"),
    "AirNet":    ("CVPR 2022",    "established FAIL (deformable conv), re-run here "
                                  "WITH the verified torchvision DCN shim installed, "
                                  "which asks the sharper question: even given a working "
                                  "DCNv2 kernel, does the op have an ONNX representation?"),
    "MoCE-IR":   ("CVPR 2025",    "mixture-of-complexity-experts, dim=48"),
    "MoCE-IR-S": ("CVPR 2025",    "small variant, dim=32"),
    "DFPIR":     ("CVPR 2025",    "degradation-aware feature perturbation, CLIP-text conditioned"),
    "HOGformer": ("AAAI 2026",    "histogram-of-oriented-gradients dynamic attention"),
    "StarIR":    ("TPAMI 2026",   "star-operation blocks + FSAS frequency attention"),
    "BioIR":     ("NeurIPS 2025", "bio-inspired retinal/cortical blocks"),
    "DSwinIR":   ("arXiv 2025",   "deformable sliding-window attention; NO released "
                                  "3-task checkpoint (contamination audit scored it from "
                                  "the authors' released output PNGs)"),
    "TUR":       ("2025",         "AirNet backbone + uncertainty head; NOT an independent "
                                  "data point -- shares AirNet's deformable conv"),
}

ORDER = ["AdaIR", "AirNet", "PromptIR", "MoCE-IR", "MoCE-IR-S", "DFPIR",
         "HOGformer", "StarIR", "BioIR", "DSwinIR", "TUR"]


# ---------------------------------------------------------------------------
# worker: runs in its own interpreter, one method
# ---------------------------------------------------------------------------
def worker(method: str, out_path: str) -> None:
    import torch
    import torch.nn as nn

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    result = {"name": method}

    # ---- build ------------------------------------------------------------
    try:
        model, nparams, build_note = _build(method)
        result["params"] = int(nparams)
        if build_note:
            result["build_note"] = build_note
    except Exception as exc:  # noqa: BLE001
        result["build_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        _emit(result)
        return

    model = model.eval()

    # ---- export ladder ----------------------------------------------------
    from src.export.to_onnx import export_onnx

    attempts = {}

    def _try(label, fn):
        try:
            fn()
            attempts[label] = "SUCCESS"
            return True
        except Exception as exc:  # noqa: BLE001
            # keep the message long enough to name the offending op: the dynamo
            # exporter puts the root cause a long way down its advice block.
            attempts[label] = f"{type(exc).__name__}: {str(exc)[:2000]}"
            return False

    ok = _try("opset17_torchscript",
              lambda: export_onnx(model, out_path, SHAPE, opset=17))
    if not ok:
        dummy = torch.randn(*SHAPE)
        ok = _try("opset20_torchscript", lambda: torch.onnx.export(
            model, dummy, out_path, input_names=["input"],
            output_names=["output"], opset_version=20,
            do_constant_folding=True, dynamic_axes=None))
        for opset in (18, 20):
            if ok:
                break
            ok = _try(f"opset{opset}_dynamo", lambda o=opset: torch.onnx.export(
                model, dummy, out_path, input_names=["input"],
                output_names=["output"], opset_version=o, dynamo=True))

    result["attempts"] = attempts
    result["export_ok"] = bool(ok)
    result["export_via"] = next((k for k, v in attempts.items() if v == "SUCCESS"), None)
    if not ok:
        _emit(result)
        return

    # ---- static op coverage ----------------------------------------------
    from src.export.op_coverage import coverage_table
    headers, rows, risks = coverage_table(out_path)
    result["op_histogram"] = {r[0]: int(r[1]) for r in rows}
    result["n_nodes"] = sum(result["op_histogram"].values())
    result["risks"] = {b: {k: v for k, v in r.items() if v} for b, r in risks.items()}
    _emit(result)


def _emit(result: dict) -> None:
    print("RESULT_JSON:" + json.dumps(result))


def _build(method: str):
    """Return (nn.Module, n_params, note). Reuses sots_overlap_audit's builders."""
    import torch
    import torch.nn as nn

    if method == "DSwinIR":
        return _build_dswinir()
    if method == "TUR":
        return _build_tur()
    if method == "AdaIR":
        return _build_adair()

    sys.path.insert(0, str(REPO_ROOT))
    import scripts.sots_overlap_audit as A

    obj = A.BUILDERS[method]()
    nparams = A.LAST_NPARAMS[0]

    if isinstance(obj, nn.Module):
        return obj, nparams, None

    # builder returned a callable -> recover the module it closes over
    cells = [c.cell_contents for c in (obj.__closure__ or ())]
    mods = [c for c in cells if isinstance(c, nn.Module)]
    tensors = [c for c in cells if torch.is_tensor(c)]
    if len(mods) != 1:
        raise RuntimeError(f"{method}: expected 1 module in closure, got {len(mods)}")
    inner = mods[0]

    if method == "AirNet":
        class AirNetExport(nn.Module):
            """m(x_query=x, x_key=x) -- AirNet's own test.py:53 inference call."""
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                out = self.m(x_query=x, x_key=x)
                return out[0] if isinstance(out, (tuple, list)) else out
        return AirNetExport(inner), nparams, "wrapped: forward(x) -> m(x_query=x, x_key=x)"

    if method == "DFPIR":
        if len(tensors) != 1:
            raise RuntimeError("DFPIR: expected the CLIP text embedding in the closure")
        class DFPIRExport(nn.Module):
            """m(x, text_code) with the CLIP text embedding frozen as a buffer.

            DFPIR conditions on a CLIP embedding of a fixed per-task degradation
            SENTENCE; its own test_3D_DFPIR.py encodes that sentence once, outside
            the per-image loop, and reuses it for every image. Baking it in as a
            constant is therefore what deployment of this model looks like -- and
            it is the choice that makes DFPIR MOST exportable, since the CLIP text
            tower never has to enter the graph. No restoration layer is touched.
            """
            def __init__(self, m, text_code):
                super().__init__()
                self.m = m
                self.register_buffer("text_code", text_code)

            def forward(self, x):
                out = self.m(x, self.text_code)
                return out[0] if isinstance(out, (tuple, list)) else out
        return (DFPIRExport(inner, tensors[0]), nparams,
                "wrapped: fixed CLIP text embedding baked in as a constant buffer "
                "(DFPIR's own test script encodes the prompt once per task)")

    if method == "StarIR":
        # builder wraps StarIR in _pad_to_factor(m, 32); 256 % 32 == 0, so at the
        # audit resolution the wrapper is the identity and the raw module is what
        # would run. Asserted, not assumed.
        assert SHAPE[-1] % 32 == 0 and SHAPE[-2] % 32 == 0
        return inner, nparams, "raw module (256 is already a multiple of StarIR's factor 32)"

    raise RuntimeError(f"{method}: builder returned a callable and no unwrap rule exists")


def _build_adair():
    """AdaIR teacher from the released adair3d.ckpt.

    sots_overlap_audit.py has no AdaIR entry -- that row came from
    scripts/sots_full_vs_clean.py, which loads the checkpoint through
    src.models.teacher_wrapper.load_teacher. That loader is strict in effect: it
    calls load_state_dict(strict=False) and then RAISES if a single key is
    missing or unexpected, and additionally asserts the parameter count. Its
    .net is the AdaIR module itself (AdaIR(decoder=True), test.py:21).
    """
    sys.path.insert(0, str(REPO_ROOT))
    from src.models.teacher_wrapper import load_teacher
    ck = REPO_ROOT / "weights_stable" / "models" / "adair3d.ckpt"
    t = load_teacher(ck, device="cpu")
    m = t.net
    return (m, sum(p.numel() for p in m.parameters()),
            "released adair3d.ckpt via teacher_wrapper.load_teacher "
            "(zero missing/unexpected keys enforced)")


def _build_dswinir():
    """DSwinIR: cannot be built, and the reason is itself the deployability answer.

    Two independent blockers, both established rather than assumed.

    (a) No weights. The contamination audit already established
        (sots_overlap_audit.json _meta.not_measured.DSwinIR) that the README's
        three-task "Haze" link is a 220 MB zip of 500 restored PNGs, not a
        checkpoint; only a single-task Rain100L model is released as weights.
        So the build+strict-load rule the other nine rows satisfy cannot be met.

    (b) The released architecture imports a custom fused CUDA extension. The
        upstream repo (github.com/Aitical/DSwinIR at f1036e3) tracks exactly two
        source files, basicsr/archs/MSDeformableNAIR.py and
        deformable_self_attention.py; everything else is an external dependency.
        deformable_self_attention.py line 11 is an UNCONDITIONAL
        `from natten.functional import na2d_qk, na2d_av`, and na2d_qk/na2d_av are
        called at lines 200/210 and 446-491 -- i.e. on the model's only attention
        path. natten is NATTEN's hand-written fused neighbourhood-attention
        kernel; it publishes no wheel for this box's torch 2.5.1+cu124 (pip falls
        back to a source build) and it has no ONNX symbolic at any opset.

    To pin the blocker on (b) empirically rather than on a missing basicsr, the
    two pieces of basicsr INFRASTRUCTURE the file imports -- an architecture
    registry decorator and a LayerNorm2d symbol -- are stubbed. Neither stub can
    affect any measurement: the module never finishes importing, so no model is
    ever constructed, and the LayerNorm2d stub raises if anything tries to use
    it. What is left is the real import that fails.
    """
    import types
    import torch.nn as nn

    tp = REPO_ROOT / "third_party" / "DSwinIR"
    sys.path.insert(0, str(tp))

    if "basicsr" not in sys.modules:
        pkg = types.ModuleType("basicsr"); pkg.__path__ = [str(tp / "basicsr")]
        archs = types.ModuleType("basicsr.archs"); archs.__path__ = [str(tp / "basicsr" / "archs")]
        utils = types.ModuleType("basicsr.utils")
        registry = types.ModuleType("basicsr.utils.registry")
        arch_util = types.ModuleType("basicsr.archs.arch_util")

        class _Registry:
            def register(self, obj=None, **kw):
                return (lambda o: o) if obj is None else obj
        registry.ARCH_REGISTRY = _Registry()

        class LayerNorm2d(nn.Module):
            def __init__(self, *a, **k):
                raise NotImplementedError(
                    "basicsr LayerNorm2d stub: import-probe only, never instantiated")
        arch_util.LayerNorm2d = LayerNorm2d

        pkg.archs, pkg.utils = archs, utils
        utils.registry = registry
        archs.arch_util = arch_util
        sys.modules.update({"basicsr": pkg, "basicsr.archs": archs,
                            "basicsr.utils": utils,
                            "basicsr.utils.registry": registry,
                            "basicsr.archs.arch_util": arch_util})

    from basicsr.archs.MSDeformableNAIR import MSDeformableNAIR   # noqa: F401
    raise RuntimeError("DSwinIR imported unexpectedly -- natten must now be present; "
                       "re-run and record the real export result")


def _build_tur():
    tp = REPO_ROOT / "third_party" / "TUR"
    sys.path.insert(0, str(tp))
    sys.path.insert(0, str(REPO_ROOT))
    import scripts.sots_overlap_audit as A
    A._install_mmcv_shim()
    import torch
    import torch.nn as nn
    from basicsr.archs.airnet_arch import AirNet_uncertainty
    ck = torch.load(str(tp / "weights" / "AirNet_TUR_3task.pth"),
                    map_location="cpu", weights_only=False)
    sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
    # queue length in the checkpoint fixes the training batch_size, as for AirNet
    bs = 32
    for k, v in sd.items():
        if k.endswith("queue") and v.ndim == 2:
            bs = v.shape[1] // 256
    m = AirNet_uncertainty(batch_size=bs)
    m.load_state_dict(sd, strict=True)
    n = sum(p.numel() for p in m.parameters())

    class TURExport(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            out = self.m(x_query=x, x_key=x)
            return out[0] if isinstance(out, (tuple, list)) else out
    return TURExport(m), n, f"strict load, batch_size={bs} from queue length"


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True))


def stage1(only=None, redo=False) -> None:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_state()
    todo = [m for m in ORDER if not only or m in only]

    for name in todo:
        rec = state.get(name)
        if rec and not redo and ("export_ok" in rec or "build_error" in rec):
            print(f"[stage1] skip {name} (recorded)")
            continue
        out_path = str(ONNX_DIR / f"{name}.onnx")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "8")
        print(f"\n[stage1] === {name} ===", flush=True)
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "worker",
             "--method", name, "--out", out_path],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
            timeout=5400, env=env)
        result = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                result = json.loads(line[len("RESULT_JSON:"):])
        if result is None:
            result = {"name": name,
                      "build_error": f"worker crashed before RESULT_JSON (exit {proc.returncode})",
                      "stdout_tail": proc.stdout[-1500:],
                      "stderr_tail": proc.stderr[-1500:]}
        result["onnx_path"] = out_path
        result["venue"], result["note"] = META[name]
        state[name] = result
        _save_state(state)
        if "build_error" in result:
            print(f"  BUILD FAILED: {result['build_error']}")
        elif result.get("export_ok"):
            print(f"  params={result['params']:,}  EXPORT OK  nodes={result['n_nodes']}")
        else:
            first = next(iter(result["attempts"].items()))
            print(f"  params={result.get('params'):,}  EXPORT FAILED on all "
                  f"{len(result['attempts'])} attempts; first: {first[0]} -> {first[1][:160]}")
    print(f"\n[stage1] state -> {STATE_PATH}")


def submit(only=None) -> None:
    import onnx
    import qai_hub as hub
    from src.export.aihub import make_calibration_data

    state = _load_state()
    for name in ORDER:
        r = state.get(name)
        if not r or not r.get("export_ok"):
            continue
        if only and name not in only:
            continue
        jobs = r.setdefault("aihub", {})
        iname = onnx.load(r["onnx_path"]).graph.input[0].name
        if "quantize" not in jobs:
            j = hub.submit_quantize_job(
                model=r["onnx_path"],
                calibration_data=make_calibration_data(iname, SHAPE, 8, 0),
                weights_dtype=hub.QuantizeDtype.INT8,
                activations_dtype=hub.QuantizeDtype.INT8,
                name=f"{name}-quantize")
            jobs["quantize"] = j.job_id
            _save_state(state)
            print(f"[submit] {name} quantize={j.job_id}")
        q = hub.get_job(jobs["quantize"])
        st = q.get_status()
        if not st.finished:
            print(f"[submit] {name} quantize still running -- {q.url}")
            continue
        if not st.success:
            jobs["error"] = f"quantize failed: {q.url}"
            _save_state(state)
            print(f"[submit] {name} quantize FAILED -- {q.url}")
            continue
        if "compile" not in jobs:
            c = hub.submit_compile_job(model=q.get_target_model(),
                                       device=hub.Device(DEVICE_NAME),
                                       options=COMPILE_OPTS,
                                       name=f"{name}-compile")
            jobs["compile"] = c.job_id
            _save_state(state)
            print(f"[submit] {name} compile={c.job_id} (not waiting)")
    _save_state(state)
    print(f"[submit] ids -> {STATE_PATH}")


def collect() -> None:
    import qai_hub as hub
    from src.export.aihub import (_extract_compute_units, _extract_latency_ms,
                                  _extract_peak_memory_mb)

    state = _load_state()
    for name in ORDER:
        r = state.get(name)
        jobs = (r or {}).get("aihub")
        if not jobs or jobs.get("error"):
            continue
        if "compile" not in jobs:
            print(f"[collect] {name}: no compile job yet")
            continue
        cj = hub.get_job(jobs["compile"])
        cs = cj.get_status()
        if not cs.finished:
            print(f"[collect] {name}: compile running -- {cj.url}")
            continue
        if not cs.success:
            jobs["error"] = f"compile failed: {cj.url}"
            jobs["compile_failure"] = str(getattr(cs, "message", ""))[:400]
            _save_state(state)
            print(f"[collect] {name}: compile FAILED -- {cj.url}")
            continue
        if "profile" not in jobs:
            p = hub.submit_profile_job(model=cj.get_target_model(),
                                       device=hub.Device(DEVICE_NAME),
                                       name=f"{name}-profile")
            jobs["profile"] = p.job_id
            _save_state(state)
            print(f"[collect] {name} profile={p.job_id}")
        pj = hub.get_job(jobs["profile"])
        ps = pj.get_status()
        if not ps.finished:
            print(f"[collect] {name}: profile running -- {pj.url}")
            continue
        if not ps.success:
            jobs["error"] = f"profile failed: {pj.url}"
            _save_state(state)
            print(f"[collect] {name}: profile FAILED -- {pj.url}")
            continue
        prof = pj.download_profile()
        units = _extract_compute_units(prof)
        total = sum(units.values())
        jobs["latency_ms"] = _extract_latency_ms(prof)
        jobs["peak_memory_mb"] = _extract_peak_memory_mb(prof)
        jobs["layers"] = total
        jobs["compute_units"] = units
        jobs["npu_pct"] = round(100.0 * sum(
            n for u, n in units.items() if u.upper() in ("NPU", "HTP", "DSP")) / total, 2) if total else None
        _save_state(state)
        print(f"[collect] {name}: {jobs['latency_ms']} ms, {total} layers, "
              f"{units}, NPU {jobs['npu_pct']}%")
    _save_state(state)


def report() -> None:
    state = _load_state()
    hdr = (f"{'method':<11}{'venue':<14}{'params':>12}  {'export':<7}  "
           f"{'latency ms':>11}  {'NPU%':>6}  blocker")
    print(hdr)
    print("-" * len(hdr))
    for name in ORDER:
        r = state.get(name)
        if not r:
            continue
        p = f"{r['params']:,}" if "params" in r else "n/a"
        if "build_error" in r:
            exp, blocker = "BUILD", r["build_error"][:70]
        elif r.get("export_ok"):
            exp, blocker = "OK", ""
        else:
            exp = "FAIL"
            blocker = list(r["attempts"].values())[0][:70]
        j = r.get("aihub", {})
        lat = f"{j['latency_ms']:.3f}" if j.get("latency_ms") else (
            "pending" if j else "-")
        npct = f"{j['npu_pct']:.1f}" if j.get("npu_pct") is not None else "-"
        print(f"{name:<11}{r.get('venue',''):<14}{p:>12}  {exp:<7}  "
              f"{lat:>11}  {npct:>6}  {blocker}")




# ---------------------------------------------------------------------------
# finalize: curated verdicts + the deliverable table
# ---------------------------------------------------------------------------
# One entry per method: (blocking_op, blocker_class, evidence). blocker_class is
# ARCHITECTURAL when the obstacle is a property of what the network COMPUTES --
# an op with no ONNX representation at any opset, control flow that depends on a
# tensor VALUE, or a hand-written CUDA kernel -- and TOOLING when a different
# exporter or a standard graph transform gets past it. The distinction is decided
# by the four-attempt ladder plus, where relevant, reading the source line.
VERDICTS = {
    "AdaIR": ("value-dependent slice in FreModule.fft (third_party/AdaIR/net/model.py:349) "
              "-> then aten::fft_fft2",
              "ARCHITECTURAL",
              "The slice extent h_/w_ comes from self.rate_conv(...).sigmoid(), i.e. a learned "
              "THRESHOLD, so the number of elements written is a value, not a shape. TorchScript "
              "opset 17 and 20: SymbolicValueError 'Rank must be 0 or 1, not 2'. Dynamo opset 18 "
              "and 20 (with onnxscript present, so the attempt is real): "
              "torch._dynamo.exc.Unsupported 'Dynamic slicing on data-dependent value is not "
              "supported', naming model.py:349 directly. Prior work "
              "(scripts/probe_adair_export.py) additionally patched the slice to a constant and "
              "the export then died on aten::fft_fft2, which has no ONNX representation at any "
              "opset -- two independent architectural blockers."),
    "AirNet": ("torchvision::deform_conv2d (mmcv.ops.modulated_deform_conv2d in the "
               "unshimmed repo)",
               "ARCHITECTURAL",
               "DCNv2's sampling grid is computed from learned offsets, so it is a dynamic "
               "gather with no ONNX operator. Verified at the source: torchvision 0.20.1's "
               "ops/_register_onnx_ops.py registers ONNX symbolics for nms, roi_align and "
               "roi_pool ONLY -- deform_conv2d is absent, hence 'unrecognized namespace' at "
               "opset 17 and 20. This run was made WITH the verified torchvision DCN shim "
               "installed, which is the stronger test: even handed a working DCNv2 kernel, the "
               "op cannot be written down in ONNX. (Shim validity is established independently "
               "in scripts/airnet_shim_check.py, which reproduces AirNet's own published BSD68 "
               "33.92/31.26/28.00 and Rain100L 34.90 to within 0.01 dB.) The dynamo path dies "
               "earlier still, on a torch.onnx internal AttributeError in batch-norm "
               "translation, so it adds nothing either way."),
    "PromptIR": (None, None,
                 "Exports first try, TorchScript opset 17. Carried forward from the earlier "
                 "sweep (reports/npu_compare_latency.json): 471.018 ms, 2597/2597 layers on NPU."),
    "MoCE-IR": ("aten::fft_rfft2 in FFTAttention; and tensor-indexed expert selection in the "
                "MoCE router",
                "ARCHITECTURAL",
                "Two independent blockers, one per exporter. TorchScript opset 17 and 20: "
                "'Exporting the operator aten::fft_rfft2 is not supported' -- moce_ir.py:332-335 "
                "is the released expert_layer (the builder passes FFTAttention, options.py's "
                "default). Dynamo opset 18 and 20: torch._dynamo.exc.Unsupported 'getitem on "
                "NNModuleVariable with key TensorVariable()' at moce_ir.py:459, "
                "'selected_experts = [self.experts[i] for i in top_k_indices.squeeze(0)]' -- "
                "WHICH SUBMODULES RUN is chosen by a tensor computed from the input. That is "
                "data-dependent control flow over the module graph itself; no static graph "
                "format can represent it without enumerating every route."),
    "MoCE-IR-S": ("aten::fft_rfft2 in FFTAttention; and tensor-indexed expert selection in the "
                  "MoCE router",
                  "ARCHITECTURAL",
                  "Identical to MoCE-IR (same code, dim=32). Not an independent data point about "
                  "the blocker, but it is an independent data point about the parameter budget: "
                  "shrinking the model 25.4M -> 11.5M does not make it exportable, because "
                  "neither blocker is about size."),
    "DFPIR": (None, None,
              "Exports first try, TorchScript opset 17. The CLIP text embedding is baked in as a "
              "constant buffer, which is what DFPIR's own test_3D_DFPIR.py does (it encodes the "
              "per-task prompt once, outside the image loop) and is the choice most favourable "
              "to DFPIR, since the CLIP text tower never enters the graph."),
    "HOGformer": (None, None,
                  "Exports first try, TorchScript opset 17 -- but into 51,176 nodes for a 16.6M "
                  "parameter model (~9x PromptIR's 5,619 at 2.1x fewer parameters), because the "
                  "histogram-of-oriented-gradients binning unrolls into thousands of "
                  "Constant/Equal/Where/ScatterND/Mod/Atan nodes. Graph size, not parameter "
                  "count, is what an NPU compiler has to swallow."),
    "StarIR": ("aten::fft_rfft2 in the FSAS frequency attention",
               "ARCHITECTURAL",
               "net/model.py:94-96 and 145-148. The FFT is not incidental: self.fft and "
               "self.fft_FSAS are nn.Parameters living IN the frequency domain "
               "(dim,1,1,patch,patch//2+1), so the trained weights only mean anything after an "
               "rfft2. TorchScript opset 17/20: operator not supported. Dynamo opset 18/20: "
               "AssertionError while executing torch._C._fft.fft_rfft2. Both exporters, four "
               "attempts, same op."),
    "BioIR": ("F.adaptive_avg_pool2d on a chunk() output (TorchScript only)",
              "TOOLING",
              "TorchScript opset 17 and 20 fail with 'ONNX export of operator "
              "adaptive_avg_pool2d, input size not accessible' -- the tracer loses the static "
              "size through the Slice that chunk() becomes, at net/model.py:116 "
              "(L2H.forward, r=16). The DYNAMO exporter at opset 18 succeeds, so the blocker is "
              "the tracer, not the network. Getting the resulting graph through the INT8 "
              "toolchain then took three standard, semantics-preserving ONNX transforms (see "
              "onnx_postprocess): self-contained re-save, function inlining, and "
              "onnxscript.optimizer, the last of which also folded 112 SplitToSequence / 224 "
              "SequenceAt away and cut the graph 14,828 -> 4,999 nodes. Friction, not a wall."),
    "DSwinIR": ("natten.functional.na2d_qk / na2d_av (custom fused CUDA extension); and no "
                "released 3-degradation checkpoint",
                "ARCHITECTURAL (by source inspection -- NOT a reproduced export failure)",
                "Weakest row in the table and labelled as such. (a) The contamination audit "
                "already established there is no 3-task checkpoint to load: the README's "
                "three-task 'Haze' link is a 220 MB zip of 500 restored PNGs. (b) The upstream "
                "repo at f1036e3 tracks exactly two source files; "
                "deformable_self_attention.py:11 is an unconditional 'from natten.functional "
                "import na2d_qk, na2d_av' and calls them at lines 200/210 and 446-491, i.e. on "
                "the only attention path, alongside an F.grid_sample deformable sampler at "
                "181/423. natten publishes no wheel for this box's torch 2.5.1+cu124 (pip falls "
                "back to a source build) and has no ONNX symbolic. With basicsr's registry and "
                "LayerNorm2d stubbed out -- stubs that cannot touch a measurement, since the "
                "module never finishes importing -- the build stops exactly at "
                "ModuleNotFoundError: No module named 'natten'."),
    "TUR": ("torchvision::deform_conv2d",
            "ARCHITECTURAL (not independent of AirNet)",
            "Same failure, same op, same two exporters as AirNet, because TUR's restorer IS "
            "AirNet's DGRN. Recorded for completeness and explicitly NOT counted as a separate "
            "data point."),
}

# Rows established before this audit, reproduced here verbatim from
# reports/npu_compare_latency.json and reports/npu_bench_s11.json. Restormer and
# NAFNet are not all-in-one methods -- they are the general-restoration backbones
# the field builds on, kept as reference points, not as members of the ten.
CARRIED = {
    "Restormer": dict(venue="CVPR 2022", params=26126644, export="OK", latency_ms=564.493,
                      layers=2402, compute_units={"NPU": 2402}, npu_pct=100.0,
                      aihub={"profile": "jpyxl26r5"},
                      note="reference backbone, not an all-in-one method"),
    "NAFNet": dict(venue="ECCV 2022", params=29159715, export="OK", latency_ms=6.110,
                   layers=1321, compute_units={"NPU": 1321}, npu_pct=100.0,
                   aihub={"profile": "jgj79yv1g"}, peak_memory_mb=103.4,
                   note="reference backbone / positive control, not an all-in-one method"),
    "ours (S11-W24-KD)": dict(venue="this work", params=16632387, export="OK", latency_ms=4.835,
                              layers=1347, compute_units={"NPU": 1347}, npu_pct=100.0,
                              note="INT8, same device and same 256x256 protocol"),
}



# Rows measured in the earlier sweep (reports/npu_compare_latency.json) under the
# identical recipe -- same device, same INT8 quantize->compile->profile, same
# 256x256 fixed shape -- and therefore folded straight into the table rather than
# re-billed to the device farm.
PRIOR_AIHUB = {
    "PromptIR": {"profile": "jp39d7exp", "latency_ms": 471.018, "layers": 2597,
                 "compute_units": {"NPU": 2597}, "npu_pct": 100.0,
                 "source": "reports/npu_compare_latency.json (earlier sweep, same recipe)"},
}

def _coverage_verdict(rec):
    if not rec.get("export_ok"):
        return "n/a (no graph)"
    risk = rec.get("risks", {}).get("qnn", {})
    unk, caut = risk.get("UNKNOWN", []), risk.get("CAUTION", [])
    if not unk and not caut:
        return "clean on the curated QNN table"
    return (f"{len(unk)} op types outside the curated QNN table "
            f"({', '.join(unk[:6])}{'...' if len(unk) > 6 else ''}); "
            f"{len(caut)} INT8-caution ({', '.join(caut)}). "
            "The table lists this project's own conv-only op set, so UNKNOWN means "
            "'not in our list', not 'proven unsupported' -- the AI Hub job is the ground truth.")


def finalize() -> None:
    state = _load_state()
    table = []
    for name in ORDER:
        r = state.get(name)
        if not r:
            continue
        blocking, klass, evidence = VERDICTS.get(name, (None, None, ""))
        j = r.get("aihub", {}) or {}
        if not j.get("latency_ms") and name in PRIOR_AIHUB:
            j = {**PRIOR_AIHUB[name], **j}
        if "build_error" in r:
            exported = "NOT TESTABLE" if name == "DSwinIR" else "BUILD FAILED"
        else:
            exported = "SUCCESS" if r.get("export_ok") else "FAILED"
        table.append({
            "method": name,
            "venue": r.get("venue"),
            "params": r.get("params"),
            "onnx_export": exported,
            "exported_via": r.get("export_via") or next(
                (k for k, v in r.get("attempts", {}).items() if v == "SUCCESS"), None),
            "onnx_nodes": r.get("n_nodes"),
            "blocking_op": blocking,
            "blocker_class": klass,
            "evidence": evidence,
            "op_coverage_verdict": _coverage_verdict(r),
            "aihub_jobs": {k: v for k, v in j.items()
                           if k in ("quantize", "compile", "profile")} or None,
            "aihub_note": j.get("error") or j.get("quantize_rejected") or j.get("source"),
            "latency_ms": j.get("latency_ms"),
            "layers": j.get("layers"),
            "compute_units": j.get("compute_units"),
            "npu_pct": j.get("npu_pct"),
            "peak_memory_mb": j.get("peak_memory_mb"),
        })
    state["_table"] = table
    state["_carried_forward"] = CARRIED
    state["_meta"] = {
        "question": "Of the ten published all-in-one restoration methods audited for "
                    "benchmark contamination in reports/sots_overlap_audit.json, which can "
                    "actually be deployed to a mobile NPU?",
        "dated": "2026-09-06",
        "the_ten": [m for m in ORDER if m != "TUR"],
        "protocol": {
            "build": "each model from its own vendored repo code with its own released "
                     "checkpoint at load_state_dict(strict=True), via the builders in "
                     "scripts/sots_overlap_audit.py; no architecture was patched or simplified",
            "export": "fixed (1,3,256,256), src.export.to_onnx.export_onnx at opset 17; on "
                      "failure, TorchScript opset 20, then the dynamo exporter at opset 18 and "
                      "20 (onnxscript installed, so those attempts are real)",
            "coverage": "src/export/op_coverage.py against the curated QNN/TFLite/TensorRT tables",
            "device": DEVICE_NAME + ", INT8 weights and activations, "
                      "--target_runtime qnn_context_binary",
            "compute_units": "counted from the profile job's execution_detail, per "
                             "src/export/aihub.py _extract_compute_units -- a compile can "
                             "succeed while layers fall back to CPU/GPU, so the layer split is "
                             "reported alongside every latency",
        },
        "environment": "no package was installed into the adair-distill or fyp training envs. "
                       "Everything ran in the existing /home/minura/venvs/sots-audit venv "
                       "(--system-site-packages), which gained exactly two additions: "
                       "onnxscript (required for the dynamo exporter to run AT ALL -- without "
                       "it every dynamo attempt returns ModuleNotFoundError, which would have "
                       "made the whole dynamo half of the ladder vacuous) and timm (a TUR "
                       "import). No GPU was used: every worker ran with CUDA_VISIBLE_DEVICES=''.",
        "shims": "one, and it is the pre-existing verified one: AirNet's (and TUR's) "
                 "mmcv.ops.modulated_deform_conv2d served by torchvision.ops.deform_conv2d, "
                 "validated in scripts/airnet_shim_check.py against AirNet's own published "
                 "BSD68 and Rain100L numbers to within 0.01 dB. It makes AirNet's row STRONGER, "
                 "not weaker: the export still fails, so the failure cannot be blamed on a "
                 "missing kernel. No other architecture was touched.",
        "wrappers": "three models' builders return a callable rather than a Module and were "
                    "re-wrapped without changing what is computed: AirNet/TUR "
                    "forward(x) -> m(x_query=x, x_key=x) (their own test.py call); DFPIR "
                    "forward(x) -> m(x, text_code) with the fixed CLIP prompt embedding as a "
                    "constant buffer (its own test script encodes it once per task); StarIR "
                    "unwrapped from its pad-to-multiple-of-32 helper, which is the identity at "
                    "256x256.",
        "scripts": ["scripts/export_audit_ten.py", "scripts/sots_overlap_audit.py",
                    "scripts/probe_adair_export.py", "scripts/npu_compare_papers.py",
                    "scripts/npu_bench_s11.py"],
    }
    _save_state(state)
    print(f"[finalize] {len(table)} rows -> {STATE_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s1 = sub.add_parser("stage1"); s1.add_argument("--only", nargs="*"); s1.add_argument("--redo", action="store_true")
    sb = sub.add_parser("submit"); sb.add_argument("--only", nargs="*")
    sub.add_parser("collect")
    sub.add_parser("finalize")
    sub.add_parser("report")
    w = sub.add_parser("worker"); w.add_argument("--method", required=True); w.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.stage == "worker":
        worker(a.method, a.out)
    elif a.stage == "stage1":
        stage1(a.only, a.redo)
    elif a.stage == "submit":
        submit(a.only)
    elif a.stage == "finalize":
        finalize()
    elif a.stage == "collect":
        collect()
    else:
        report()
