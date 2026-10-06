"""Diagnose the final S48 decoder. Run from the repository root.

The SOTS subset is the first 100 inputs in sorted filename order. CKA and
readouts use the first 30 sorted images per task, split 15/15 for readouts.
Receptive fields use the first 20, centre-cropped to at most 256 x 256 to
bound gradient memory; radii are therefore measured within that crop.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT, psnr_ssim
from src.models.nafnet import NAFBlock
from src.models.teacher_wrapper import load_teacher
from src.models.theory_blocks import dark_channel_prior
from src.train.train import build_model
from src.utils.config import teacher_checkpoint

CKPT = Path(
    "runs/1p5b/S48-ENCKD/"
    "S48-ENCKD_seed0_20260928_195630/last.pth"
)
OUT = Path("reports/decoder_block/diag_results.json")
ROOT = Path("data/test")
TASKS = {
    "denoise": ROOT / "denoise/bsd68",
    "derain": ROOT / "derain/rain100L",
    "dehaze": ROOT / "dehaze/sots_clean",
}
TEACHER_LEVELS = (
    "decoder_level3",
    "decoder_level2",
    "decoder_level1",
    "refinement",
)
torch.set_num_threads(8)


def select_device():
    if torch.cuda.is_available():
        try:
            if torch.cuda.mem_get_info(0)[0] > 8 * 1024**3:
                return torch.device("cuda:0")
        except RuntimeError:
            pass
    return torch.device("cpu")


def ema_weights(ck, model):
    """Find the saved EMA parameter mapping; fail instead of using raw weights."""
    param_names = set(dict(model.named_parameters()))
    candidates = []

    def visit(obj):
        if not isinstance(obj, dict):
            return
        tensors = {k: v for k, v in obj.items()
                   if isinstance(k, str) and torch.is_tensor(v)}
        for prefix in ("", "module.", "model.", "net."):
            normalized = {
                (k[len(prefix):] if prefix and k.startswith(prefix) else k): v
                for k, v in tensors.items()
            }
            overlap = param_names.intersection(normalized)
            if overlap:
                candidates.append((len(overlap), normalized))
        for value in obj.values():
            if isinstance(value, dict):
                visit(value)

    for key in ("ema", "model_ema", "ema_model", "ema_state_dict"):
        if key in ck:
            visit(ck[key])
            obj = ck[key]
            if isinstance(obj, dict) and isinstance(obj.get("shadow_params"), (list, tuple)):
                seq = obj["shadow_params"]
                if len(seq) == len(param_names):
                    return dict(zip(dict(model.named_parameters()), seq)), key
    if not candidates:
        raise RuntimeError(
            "Checkpoint has no recognizable EMA weights; trainer.validate "
            "evaluates EMA, so raw model weights would be incomparable."
        )
    count, weights = max(candidates, key=lambda item: item[0])
    if count != len(param_names):
        missing = sorted(param_names - set(weights))
        raise RuntimeError(f"EMA contains {count}/{len(param_names)} parameters; "
                           f"missing examples: {missing[:8]}")
    return weights, "saved EMA mapping"


def load_student(device):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    weights, source = ema_weights(ck, model)
    state = model.state_dict()
    for name in dict(model.named_parameters()):
        state[name] = weights[name]
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    if len(model.decoders) != 4:
        raise RuntimeError(f"Expected four decoder stages, found {len(model.decoders)}")
    return model, ck, source


def dataset(task):
    if task == "denoise":
        ds = build_dataset(task, TASKS[task], sigma=25, seed_mode="filename")
        if len(ds) != 68:
            raise RuntimeError(f"BSD68 has {len(ds)} images, expected 68")
        return iter(ds)
    ds = build_dataset(task, TASKS[task])
    if task == "derain" and len(ds) != 100:
        raise RuntimeError(f"Rain100L has {len(ds)} images, expected 100")
    if task == "dehaze":
        if len(ds) < 100:
            raise RuntimeError(f"SOTS has only {len(ds)} images")
        return islice(iter(ds), 100)
    return iter(ds)


def stage_module_names(model):
    """The last active module in each StudentV3 decoder stage."""
    names = []
    for i in range(4):
        name = f"decoders.{i}"
        if i == 0 and model.dec_strip is not None:
            name = "dec_strip"
        for attr, key in (
            ("streak_gates", str(i)), ("freq_gates", str(i)),
            ("band_gates", str(i)), ("reparam_blocks", str(i)),
            ("task_routing", f"dec{i}"), ("pafb", f"dec{i}"),
        ):
            group = getattr(model, attr, None)
            if group is not None and key in group:
                name = f"{attr}.{key}"
        if getattr(model, "dec_cond", None) is not None:
            name = f"dec_cond.{i}"
        names.append(name)
    return names


def teacher_module_names(teacher):
    available = dict(teacher.net.named_modules())
    if all(name in available for name in TEACHER_LEVELS):
        return list(TEACHER_LEVELS)
    candidates = sorted(
        (name for name in available if name.startswith("decoder_level")),
        reverse=True,
    )
    if "refinement" in available:
        candidates.append("refinement")
    if len(candidates) != 4:
        raise RuntimeError(
            "Could not identify four teacher decoder levels. Available "
            f"decoder modules: {[n for n in available if 'decoder' in n or 'refinement' in n]}"
        )
    return candidates


@contextmanager
def identity_blocks(blocks):
    saved = []
    try:
        with torch.no_grad():
            for block in blocks:
                if not isinstance(block, NAFBlock):
                    raise TypeError(f"Expected NAFBlock, got {type(block).__name__}")
                for p in (block.beta, block.gamma):
                    saved.append((p, p.detach().clone()))
                    p.zero_()
        yield
    finally:
        with torch.no_grad():
            for p, old in saved:
                p.copy_(old)


@contextmanager
def bypass(module):
    handle = module.register_forward_hook(lambda _m, inp, _out: inp[0])
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def remove_skip(model, i):
    latest = {}
    up_handle = model.ups[i].register_forward_hook(
        lambda _m, _inp, out: latest.__setitem__("up", out)
    )
    dec_handle = model.decoders[i].register_forward_pre_hook(
        lambda _m, _inp: (latest["up"],)
    )
    try:
        yield
    finally:
        dec_handle.remove()
        up_handle.remove()


@contextmanager
def ablation(model, kind, i=None, j=None):
    if kind == "block":
        with identity_blocks([model.decoders[i][j]]):
            yield
    elif kind == "stage":
        with identity_blocks(list(model.decoders[i])):
            yield
    elif kind == "middle":
        blocks = [m for m in model.middle_blks if isinstance(m, NAFBlock)]
        with identity_blocks(blocks):
            yield
    elif kind == "skip":
        with remove_skip(model, i):
            yield
    elif kind == "dec_strip":
        with bypass(model.dec_strip):
            yield
    elif kind == "mid_strip":
        with bypass(model.mid_strip):
            yield
    elif kind == "streak":
        with bypass(model.streak_gates[str(i)]):
            yield
    else:
        raise ValueError(kind)


def ablation_specs(model):
    specs = []
    for i, stage in enumerate(model.decoders):
        for j, block in enumerate(stage):
            if not isinstance(block, NAFBlock):
                raise TypeError(f"decoders.{i}.{j} is not a NAFBlock")
            specs.append((f"decoders.{i}.block.{j}", "block", i, j))
        specs.append((f"decoders.{i}.whole_stage", "stage", i, None))
        specs.append((f"skip.{i}", "skip", i, None))
    if model.dec_strip is not None:
        specs.append(("dec_strip", "dec_strip", None, None))
    if model.streak_gates is not None:
        for i in (2, 3):
            if str(i) in model.streak_gates:
                specs.append((f"streak_gates.{i}", "streak", i, None))
    specs.append(("middle_blks.whole_stage", "middle", None, None))
    if model.mid_strip is not None:
        specs.append(("mid_strip", "mid_strip", None, None))
    return specs


def anatomy_accumulator():
    return {
        "spectrum": torch.zeros(3, dtype=torch.float64),
        "rain": torch.zeros(4, dtype=torch.float64),
        "haze": torch.zeros(4, dtype=torch.float64),
    }


def update_anatomy(acc, task, inp, gt, out):
    err = out.clamp(0, 1) - gt
    _, _, h, w = err.shape
    with torch.no_grad():
        power = torch.fft.rfft2(err, norm="ortho").abs().square().sum(1)
        fy = torch.fft.fftfreq(h, device=err.device)[:, None]
        fx = torch.fft.rfftfreq(w, device=err.device)[None, :]
        radius = torch.sqrt(fx.square() + fy.square()) / 0.5
        bands = (radius < 0.125,
                 (radius >= 0.125) & (radius < 0.5),
                 radius >= 0.5)
        weights = torch.ones(w // 2 + 1, device=err.device)
        if w % 2 == 0:
            weights[1:-1] = 2
        else:
            weights[1:] = 2
        for k, band in enumerate(bands):
            acc["spectrum"][k] += (power[:, band] * weights[None, fx.expand(h, -1)[band]
                                                            .long().clamp(0, len(weights)-1)]
                                   ).sum().double().cpu()

        mse_map = err.square().mean(1, keepdim=True)
        if task == "derain":
            mask = F.max_pool2d(
                ((inp - gt).abs().amax(1, keepdim=True) > 8 / 255).float(),
                3, stride=1, padding=1,
            ).bool()
            for k, m in enumerate((mask, ~mask)):
                acc["rain"][2*k] += mse_map[m].sum().double().cpu()
                acc["rain"][2*k+1] += m.sum().double().cpu()
        if task == "dehaze":
            dark = dark_channel_prior(inp)
            lo = dark.flatten().quantile(0.3)
            hi = dark.flatten().quantile(0.7)
            for k, m in enumerate((dark >= hi, dark <= lo)):
                acc["haze"][2*k] += mse_map[m].sum().double().cpu()
                acc["haze"][2*k+1] += m.sum().double().cpu()


def finish_anatomy(acc, task):
    spectrum = acc["spectrum"]
    result = {
        "radial_error_energy_share": {
            "low_lt_1_8_nyquist": float(spectrum[0] / spectrum.sum()),
            "mid_1_8_to_1_2_nyquist": float(spectrum[1] / spectrum.sum()),
            "high_ge_1_2_nyquist": float(spectrum[2] / spectrum.sum()),
        },
        "radial_frequency_definition": "Euclidean cycles/pixel divided by 0.5; "
                                       "rFFT conjugate bins weighted by two",
    }
    if task == "derain":
        a = acc["rain"]
        result["rain_pixels"] = {
            "mask": "max RGB |input-GT| > 8/255, dilated 3x3",
            "streak_mse": float(a[0] / a[1]) if a[1] else None,
            "other_mse": float(a[2] / a[3]) if a[3] else None,
            "streak_fraction": float(a[1] / (a[1] + a[3])),
        }
    if task == "dehaze":
        a = acc["haze"]
        result["haze_pixels"] = {
            "mask": "7x7 input dark channel; top/bottom 30% within each image",
            "dense_mse": float(a[0] / a[1]) if a[1] else None,
            "light_mse": float(a[2] / a[3]) if a[3] else None,
        }
    return result


def capture(model, x, names, prefix=""):
    modules = dict(model.named_modules())
    got = {}
    handles = []
    for name in names:
        handles.append(modules[name].register_forward_hook(
            lambda _m, _inp, out, name=name: got.__setitem__(
                name, out.detach().cpu()
            )
        ))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    missing = set(names) - set(got)
    if missing:
        raise RuntimeError(f"{prefix} hooks did not fire: {sorted(missing)}")
    return got


class Moments:
    def __init__(self, dx, dy):
        self.n = 0
        self.sx = torch.zeros(dx, dtype=torch.float64)
        self.sy = torch.zeros(dy, dtype=torch.float64)
        self.xx = torch.zeros(dx, dx, dtype=torch.float64)
        self.yy = torch.zeros(dy, dy, dtype=torch.float64)
        self.xy = torch.zeros(dx, dy, dtype=torch.float64)

    def add(self, x, y):
        x, y = x.double(), y.double()
        self.n += len(x)
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xx += x.T @ x
        self.yy += y.T @ y
        self.xy += x.T @ y

    def centered(self):
        xx = self.xx - torch.outer(self.sx, self.sx) / self.n
        yy = self.yy - torch.outer(self.sy, self.sy) / self.n
        xy = self.xy - torch.outer(self.sx, self.sy) / self.n
        return xx, yy, xy

    def cka(self):
        xx, yy, xy = self.centered()
        return float(xy.square().sum() /
                     torch.sqrt(xx.square().sum() * yy.square().sum()))

    def ridge(self):
        xx, _, xy = self.centered()
        lam = 1e-3 * torch.trace(xx) / xx.shape[0]
        coef = torch.linalg.solve(
            xx + lam * torch.eye(xx.shape[0], dtype=xx.dtype), xy
        )
        bias = self.sy / self.n - (self.sx / self.n) @ coef
        return coef.float(), bias.float(), float(lam)


def sampled_rows(feature, indices):
    return feature.flatten(2)[0, :, indices].T.contiguous()


def readout_psnr(feature, gt, fit):
    coef, bias, _ = fit
    pred = F.conv2d(feature, coef.T[:, :, None, None], bias).clamp(0, 1)
    p = pred[0].permute(1, 2, 0).numpy()
    q = gt[0].permute(1, 2, 0).numpy()
    return psnr_ssim(p, q, ADAIR_DEFAULT)[0]


def representation_diagnostics(student, teacher, device, s_names, t_names):
    results = {}
    for task in TASKS:
        cka = [None] * 4
        ridge = [{"student": None, "teacher": None} for _ in range(4)]
        fits = [None] * 4
        scores = [{"student": [], "teacher": []} for _ in range(4)]
        sizes = [None] * 4
        count = 0
        for index, (_, degraded, clean) in enumerate(islice(dataset(task), 30)):
            x = degraded[None].to(device)
            sf = capture(student, x, s_names, "student")
            tf = capture(teacher.net, x, t_names, "teacher")
            for level in range(4):
                s = sf[s_names[level]]
                t_native = tf[t_names[level]]
                t = F.interpolate(t_native, size=s.shape[-2:],
                                  mode="bilinear", align_corners=False)
                gt = F.adaptive_avg_pool2d(clean[None], s.shape[-2:])
                sizes[level] = {
                    "student_hw": list(s.shape[-2:]),
                    "teacher_native_hw": list(t_native.shape[-2:]),
                    "comparison_hw": list(s.shape[-2:]),
                }
                npos = s.shape[-2] * s.shape[-1]
                generator = torch.Generator().manual_seed(
                    20261005 + 100000 * list(TASKS).index(task)
                    + 1000 * level + index
                )
                idx = torch.randint(npos, (2000,), generator=generator)
                sr = sampled_rows(s, idx)
                tr = sampled_rows(t, idx)
                yr = sampled_rows(gt, idx)
                if cka[level] is None:
                    cka[level] = Moments(sr.shape[1], tr.shape[1])
                    ridge[level]["student"] = Moments(sr.shape[1], 3)
                    ridge[level]["teacher"] = Moments(tr.shape[1], 3)
                cka[level].add(sr, tr)
                if index < 15:
                    ridge[level]["student"].add(sr, yr)
                    ridge[level]["teacher"].add(tr, yr)
                else:
                    for kind, feature in (("student", s), ("teacher", t)):
                        scores[level][kind].append(
                            readout_psnr(feature, gt, fits[level][kind])
                        )
            if index == 14:
                for level in range(4):
                    fits[level] = {
                        kind: ridge[level][kind].ridge()
                        for kind in ("student", "teacher")
                    }
            count += 1
        if count != 30:
            raise RuntimeError(f"{task}: expected 30 representation images, got {count}")
        results[task] = []
        for level in range(4):
            results[task].append({
                "student_module": s_names[level],
                "teacher_module": t_names[level],
                "resolution": sizes[level],
                "linear_cka": cka[level].cka(),
                "readout_psnr": {
                    kind: sum(scores[level][kind]) / len(scores[level][kind])
                    for kind in ("student", "teacher")
                },
                "ridge_lambda": {
                    kind: fits[level][kind][2]
                    for kind in ("student", "teacher")
                },
            })
    return {
        "protocol": "First 30 sorted images/task; 2000 random spatial draws "
                    "with replacement per image and level for pooled linear CKA. "
                    "Ridge fits on first 15 images using those draws; PSNR is "
                    "per-image averaged over all pixels of the final 15. Teacher "
                    "features are bilinearly aligned to each student level; clean "
                    "targets are average-pooled to that resolution. Ridge lambda "
                    "is 0.001 times mean centered feature variance.",
        "tasks": results,
    }


def center_crop(x, maximum=256):
    h, w = x.shape[-2:]
    ch, cw = min(h, maximum), min(w, maximum)
    ch -= ch % 16
    cw -= cw % 16
    y, z = (h - ch) // 2, (w - cw) // 2
    return x[..., y:y+ch, z:z+cw]


def receptive_field_radii(model, x, names):
    modules = dict(model.named_modules())
    got = {}
    handles = [
        modules[name].register_forward_hook(
            lambda _m, _inp, out, name=name: got.__setitem__(name, out)
        )
        for name in names
    ]
    try:
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            model(x)
            records = []
            for i, name in enumerate(names):
                f = got[name]
                scalar = f[0, :, f.shape[-2] // 2, f.shape[-1] // 2].sum()
                grad = torch.autograd.grad(
                    scalar, x, retain_graph=i < len(names)-1
                )[0].abs().sum(1)[0]
                h, w = grad.shape
                yy = torch.arange(h, device=grad.device) - h // 2
                xx = torch.arange(w, device=grad.device) - w // 2
                radius = torch.sqrt(yy[:, None].square()
                                    + xx[None, :].square()).flatten()
                order = torch.argsort(radius)
                mass = grad.flatten()[order]
                total = mass.sum()
                if not torch.isfinite(total) or total <= 0:
                    raise RuntimeError(f"Invalid receptive-field gradient at {name}")
                threshold = torch.searchsorted(mass.cumsum(0), 0.9 * total)
                r90 = radius[order[threshold]].item()
                border = torch.zeros_like(grad, dtype=torch.bool)
                border[:8] = border[-8:] = True
                border[:, :8] = border[:, -8:] = True
                records.append({
                    "r90_pixels": r90,
                    "border_8px_mass_fraction": float(grad[border].sum() / total),
                })
            return records
    finally:
        for handle in handles:
            handle.remove()
        got.clear()


def erf_diagnostics(student, teacher, device, s_names, t_names):
    result = {}
    for task in TASKS:
        rows = []
        for _, degraded, _ in islice(dataset(task), 20):
            x = center_crop(degraded[None]).to(device)
            sr = receptive_field_radii(student, x, s_names)
            tr = receptive_field_radii(teacher.net, x, t_names)
            rows.append({"crop_hw": list(x.shape[-2:]),
                         "student": sr, "teacher": tr})
        if len(rows) != 20:
            raise RuntimeError(f"{task}: expected 20 ERF images, got {len(rows)}")
        result[task] = {
            "per_image": rows,
            "mean_r90_pixels": {
                kind: [
                    sum(row[kind][i]["r90_pixels"] for row in rows) / len(rows)
                    for i in range(4)
                ]
                for kind in ("student", "teacher")
            },
        }
    return {
        "protocol": "First 20 sorted images/task; centred at-most-256x256 crop, "
                    "multiple of 16. Gradient of each level's centre feature "
                    "pixel summed over channels with respect to RGB input. "
                    "Radius encloses 90% of absolute gradient mass inside crop. "
                    "Border mass reports potential crop truncation.",
        "tasks": result,
    }


def decoder_cost(model, device):
    names = dict(model.named_modules())
    groups = []
    for i in range(4):
        prefixes = [f"ups.{i}", f"decoders.{i}"]
        if i == 0 and model.dec_strip is not None:
            prefixes.append("dec_strip")
        for attr, key in (
            ("streak_gates", str(i)), ("freq_gates", str(i)),
            ("band_gates", str(i)), ("reparam_blocks", str(i)),
            ("task_routing", f"dec{i}"), ("pafb", f"dec{i}"),
        ):
            group = getattr(model, attr, None)
            if group is not None and key in group:
                prefixes.append(f"{attr}.{key}")
        if getattr(model, "dec_cond", None) is not None:
            prefixes.append(f"dec_cond.{i}")
        groups.append(prefixes)

    macs = [0] * 4
    handles = []
    for name, module in names.items():
        if not isinstance(module, nn.Conv2d):
            continue
        owners = [
            i for i, prefixes in enumerate(groups)
            if any(name == prefix or name.startswith(prefix + ".")
                   for prefix in prefixes)
        ]
        if len(owners) == 1:
            owner = owners[0]

            def hook(m, _inp, out, owner=owner):
                kh, kw = m.kernel_size
                macs[owner] += (
                    kh * kw * (m.in_channels // m.groups) * m.out_channels
                    * out.shape[-2] * out.shape[-1]
                )

            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, 256, 256, device=device))
    finally:
        for handle in handles:
            handle.remove()

    cost = []
    for i, prefixes in enumerate(groups):
        unique = {}
        for prefix in prefixes:
            for p in names[prefix].parameters():
                unique[id(p)] = p
        cost.append({
            "stage": i,
            "modules": prefixes,
            "parameters": sum(p.numel() for p in unique.values()),
            "conv2d_macs": macs[i],
        })
    return {
        "input_shape": [1, 3, 256, 256],
        "mac_definition": "Conv2d only: kh*kw*(cin/groups)*cout*Hout*Wout",
        "stages": cost,
    }


def main():
    device = select_device()
    student, ck, ema_source = load_student(device)
    teacher = load_teacher(teacher_checkpoint("all_in_one"),
                           device=device).eval()
    s_names = stage_module_names(student)
    t_names = teacher_module_names(teacher)

    results = {
        "checkpoint": str(CKPT),
        "iteration": ck.get("iteration"),
        "weights": ema_source,
        "device": str(device),
        "sets": {
            "denoise": "BSD68, all 68, sigma 25, filename-seeded noise",
            "derain": "Rain100L, all 100",
            "dehaze": "SOTS clean, first 100 sorted input filenames",
        },
        "student_stages": s_names,
        "teacher_stages": t_names,
        "baseline": {},
        "ablations": {},
        "error_anatomy": {},
    }

    for task in TASKS:
        anatomy = anatomy_accumulator()

        def baseline_fn(x, task=task, anatomy=anatomy):
            out = student(x)
            # The locked harness receives the unmodified model output.
            # Anatomy uses the display-range-clamped restoration.
            return out

        # Capture anatomy in the same traversal as the locked baseline harness.
        samples = dataset(task)

        def annotated_samples():
            for name, degraded, clean in samples:
                yield name, degraded, clean

        # evaluate calls model_fn after moving inputs to the selected device.
        # Pair the corresponding clean tensor by advancing a second, identical
        # deterministic dataset iterator.
        clean_iter = iter(dataset(task))

        def measured_fn(x, task=task):
            _, _, clean = next(clean_iter)
            out = baseline_fn(x)
            update_anatomy(anatomy, task, x, clean[None].to(device), out)
            return out

        baseline = evaluate(measured_fn, annotated_samples(), name=task,
                            config=ADAIR_DEFAULT, device=device,
                            keep_per_image=False)
        results["baseline"][task] = {
            "psnr": baseline.psnr, "ssim": baseline.ssim,
            "n_images": baseline.n_images,
        }
        results["error_anatomy"][task] = finish_anatomy(anatomy, task)

    for label, kind, i, j in ablation_specs(student):
        results["ablations"][label] = {}
        with ablation(student, kind, i, j):
            for task in TASKS:
                measurement = evaluate(
                    student, dataset(task), name=f"{task}:{label}",
                    config=ADAIR_DEFAULT, device=device,
                    keep_per_image=False,
                )
                results["ablations"][label][task] = {
                    "psnr": measurement.psnr,
                    "delta_psnr": measurement.psnr
                                  - results["baseline"][task]["psnr"],
                    "n_images": measurement.n_images,
                }

    results["representations"] = representation_diagnostics(
        student, teacher, device, s_names, t_names
    )
    student.requires_grad_(False)
    results["receptive_field"] = erf_diagnostics(
        student, teacher, device, s_names, t_names
    )
    results["decoder_cost"] = decoder_cost(student, device)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("device:", device, "| checkpoint iteration:", ck.get("iteration"))
    print("baseline PSNR:", {
        task: round(results["baseline"][task]["psnr"], 4) for task in TASKS
    })
    print("ablations:", len(results["ablations"]),
          "| wrote:", OUT)


if __name__ == "__main__":
    main()
