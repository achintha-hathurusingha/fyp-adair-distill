"""Training loop for the normalization quality ablation (Task 1.5b).

Built to the standing rules: config-driven, seeded, fully resumable, and every
run writes a directory with the resolved config, git hash and `pip freeze`.

Diagnostics are the point of this task, not an afterthought. Alongside PSNR/SSIM
we log **gradient norm** and **mean activation magnitude per pyramid level**,
because those are what separate a *trainability* failure (activations or
gradients blowing up / collapsing) from a *capacity* failure (stable training
that simply plateaus lower). Neither can be recovered after the fact.

Validation always goes through the locked harness ``src/eval/evaluate.py`` — no
inline metrics anywhere.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.data.datasets import build_dataset
from src.eval.evaluate import evaluate
from src.eval.metrics import ADAIR_DEFAULT
from src.losses.frequency import spectrum_loss
from src.losses.reconstruction import build_loss
from src.models.norms import (AffineClampNorm2d, LayerNorm2dClamp,
                              reset_clamp_engagement)
from src.utils.logging import get_logger
from src.utils.seeding import capture_rng_state, restore_rng_state, seed_everything


@dataclass
class TrainState:
    """Everything needed to resume exactly."""

    iteration: int = 0
    best_psnr: float = -1.0
    history: list[dict[str, Any]] = field(default_factory=list)


class EMA:
    """Exponential moving average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(),
                                                     alpha=1 - self.decay)

    def copy_to(self, model: nn.Module) -> dict:
        """Swap EMA weights in, returning the originals for restoration."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                  if k in self.shadow}
        model.load_state_dict({**model.state_dict(),
                               **{k: v.to(next(model.parameters()).dtype)
                                  for k, v in self.shadow.items()}},
                              strict=False)
        return backup

    def restore(self, model: nn.Module, backup: dict) -> None:
        model.load_state_dict({**model.state_dict(), **backup}, strict=False)

    def state_dict(self) -> dict:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict) -> None:
        self.shadow = {k: v.clone() for k, v in sd.items()}


@torch.no_grad()
def activation_stats(model: nn.Module, sample: torch.Tensor) -> dict[str, float]:
    """Mean |activation| at each encoder stage — the trainability diagnostic.

    A healthy network keeps these bounded and comparable across depth. Runaway
    growth (or collapse) through the pyramid is the signature of a normalisation
    removal that has destabilised training, as distinct from one that merely
    costs accuracy.
    """
    stats: dict[str, float] = {}
    handles = []

    def hook(name):
        def fn(_module, _inp, out):
            if isinstance(out, torch.Tensor):
                stats[name] = float(out.detach().abs().mean())
        return fn

    was_training = model.training
    model.eval()
    for i, enc in enumerate(model.encoders):
        handles.append(enc.register_forward_hook(hook(f"enc{i}")))
    handles.append(model.middle_blks.register_forward_hook(hook("middle")))
    try:
        model(sample)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return stats


def grad_norm(model: nn.Module) -> float:
    """Global L2 gradient norm across all parameters."""
    return params_grad_norm(model.parameters())


def params_grad_norm(params) -> float:
    """Global L2 gradient norm across an iterable of parameters."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().norm(2)) ** 2
    return total ** 0.5


def read_name_list(path: Path) -> set[str]:
    """Image names from a list file: first token per line; '#' starts a comment."""
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line.split()[0])
    if not names:
        raise ValueError(f"{path} lists no image names")
    return names


def _in_name_list(name: str, names: set[str]) -> bool:
    """Exact sample name, or its scene id (the part before the first '_', so a
    dehaze list can name SOTS scenes like '0001' for hazy images '0001_0.8_0.2')."""
    return name in names or name.split("_", 1)[0] in names


class Trainer:
    """Fixed-iteration trainer with resumable state and diagnostic logging."""

    def _capture_student_middle(self, _module, _inp, out: torch.Tensor) -> None:
        """Forward hook on ``model.middle_blks``, capturing its output for the
        feature-KD loss. Registered only when ``feat_weight > 0`` (see
        ``__init__``), so this never runs — and never costs anything — for
        any existing baseline or kd_freq config."""
        self._student_middle_capture = out

    def _setup_enc_feat(self, ef: dict, cfg: dict, device) -> None:
        """Encoder/skip feature KD: validate ``distill.enc_feat``, size one 1x1
        adapter per pair from a dummy forward, and hook both networks.

        ``distill.enc_feat``: ``{weight: w, loss: l1|charbonnier, pairs:
        [{student: enc0, teacher: encoder_level1}, ...]}``. ``student`` names an
        index into ``model.encoders``; ``teacher`` names a submodule of the live
        teacher's ``net``.
        """
        from src.models.feature_adapter import FeatureAdapter
        weight = float(ef.get("weight", 0.0))
        pairs = list(ef.get("pairs") or [])
        if weight <= 0 or not pairs:
            raise ValueError("distill.enc_feat needs weight > 0 and a non-empty pairs list")
        if self.teacher is None or self.use_cached_teacher:
            raise ValueError("distill.enc_feat needs a LIVE teacher (the cache holds only "
                             "response + latent_pre)")
        if self.task_teachers:
            raise ValueError("distill.enc_feat with distill.teacher_by_task is not supported: "
                             "the encoder targets would come from a different teacher than "
                             "the routed response targets")
        self.enc_feat_weight = weight
        self.enc_feat_loss = str(ef.get("loss", "l1")).lower()
        if self.enc_feat_loss not in ("l1", "charbonnier"):
            raise ValueError(f"distill.enc_feat.loss must be l1 or charbonnier, "
                             f"got {self.enc_feat_loss!r}")
        encoders = getattr(self.model, "encoders", None)
        net = getattr(self.teacher, "net", None)
        if encoders is None or net is None:
            raise ValueError("distill.enc_feat needs a student with .encoders and a "
                             "teacher with .net")
        for p in pairs:
            s, t = str(p["student"]), str(p["teacher"])
            if not (s.startswith("enc") and s[3:].isdigit() and int(s[3:]) < len(encoders)):
                raise ValueError(f"distill.enc_feat student {s!r} must be enc0..enc{len(encoders) - 1}")
            if not hasattr(net, t):
                raise ValueError(f"distill.enc_feat teacher {t!r} is not a submodule of the teacher")
            self.enc_feat_pairs.append({"student": s, "teacher": t})

        def s_hook(name):
            def f(_m, _i, out):
                self._enc_capture[name] = out
            return f

        def t_hook(name):
            def f(_m, _i, out):
                self._enc_teacher_capture[name] = out
            return f
        self._enc_hook_handles = []
        for p in self.enc_feat_pairs:
            self._enc_hook_handles.append(
                encoders[int(p["student"][3:])].register_forward_hook(s_hook(p["student"])))
            self._enc_hook_handles.append(
                getattr(net, p["teacher"]).register_forward_hook(t_hook(p["teacher"])))
        # Shapes from one tiny forward of each network, so the adapters are sized
        # from what the modules actually emit, not from assumed geometry.
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            probe = torch.zeros(1, 3, 64, 64, device=device)
            self.model(probe)
            self.teacher(probe)
        self.model.train(was_training)
        self._student_middle_capture = None   # the probe also fired the bottleneck hook
        adapters = {}
        for p in self.enc_feat_pairs:
            so = self._enc_capture[p["student"]]
            to = self._enc_teacher_capture[p["teacher"]]
            scale = to.shape[-1] / so.shape[-1]
            key = f"{p['student']}__{p['teacher']}"
            adapters[key] = FeatureAdapter(so.shape[1], to.shape[1], scale_factor=scale)
            p["key"] = key
            self.log.info(f"encoder feature KD: student {p['student']} {so.shape[1]}ch -> "
                          f"teacher {p['teacher']} {to.shape[1]}ch (scale {scale}) | "
                          f"weight {weight} | distance {self.enc_feat_loss}")
        self.enc_adapters = nn.ModuleDict(adapters).to(device)
        self._enc_capture.clear()
        self._enc_teacher_capture.clear()

    def _enc_feat_term(self, kd_mask) -> torch.Tensor:
        """Mean over pairs of the per-pair feature distance, fp32, same sample mask
        as the response term."""
        terms = []
        for p in self.enc_feat_pairs:
            s = self._enc_capture.get(p["student"])
            t = self._enc_teacher_capture.get(p["teacher"])
            if s is None or t is None:
                raise RuntimeError(f"distill.enc_feat: hook for {p['student']} / "
                                   f"{p['teacher']} did not fire this step")
            with torch.autocast("cuda", enabled=False):
                t = t.float()
                a = self.enc_adapters[p["key"]].match_target(s.float(), t)
                d = (a - t).abs() if self.enc_feat_loss == "l1" else \
                    torch.sqrt((a - t) ** 2 + self.feat_eps * self.feat_eps)
                if kd_mask is not None:
                    d = d[kd_mask] if bool(kd_mask.any()) else d * 0.0
                terms.append(d.mean())
        self._enc_capture.clear()
        self._enc_teacher_capture.clear()
        return sum(terms) / len(terms)

    def __init__(self, model: nn.Module, loader, cfg: dict, run_dir: Path, *,
                 device: str = "cuda", val_root: Path | None = None,
                 val_tasks: dict[str, Path] | None = None) -> None:
        self.model = model.to(device)
        self.loader = loader
        # micro-batch the data stream resumed at (set by load_checkpoint)
        self.data_offset: int | None = None
        # Per-micro-batch values of each logged loss term since the last log, so the
        # history can report window AVERAGES (`<term>_avg`) on the same window as
        # `loss`, next to the single-batch `<term>_last` (pipeline review, finding 6).
        self._win: dict[str, list[float]] = {}
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.val_root = val_root
        # Multi-task validation (kd_feature_multitask B0V2 eval-gap fix — see
        # reports/kd_feature_multitask/plan.md, section 4): a {task: root}
        # mapping, one held-out set PER task. Set only for a mixed_task run
        # whose config actually asks for it (train.py); every existing
        # single-task arm leaves this None and validate() takes the original
        # single-val_root/val_task path below, unchanged.
        self.val_tasks = val_tasks
        # Which task validation runs on. Defaults to denoise so B0-denoise
        # and B0-v2 are unchanged; a single-task run overrides it, because
        # validating a dehaze model on BSD68 measures nothing it trains for.
        # Irrelevant when val_tasks is set (each task carries its own name).
        self.val_task = (cfg.get("eval") or {}).get("val_task", "denoise")
        # Optional validation subsets: eval.val_lists = {task: list file}. Absent ->
        # identical behaviour. A listed task reports psnr_<task> on the full set as
        # before AND psnr_<task>_val on the subset, which then drives the mean used
        # for best.pth (decision 2026-10-06: dehaze validates on clear-GT SOTS).
        from src.utils.config import REPO_ROOT as _ROOT
        self.val_lists: dict[str, set[str]] = {}
        for _task, _rel in ((cfg.get("eval") or {}).get("val_lists") or {}).items():
            if _task == "denoise":
                raise ValueError("eval.val_lists does not support denoise (per-sigma sets)")
            _p = Path(_rel) if Path(_rel).is_absolute() else _ROOT / _rel
            self.val_lists[_task] = read_name_list(_p)
        # Rain100L GTs that are pixel-identical to BSD400 denoise-training images.
        _ov = _ROOT / "src" / "eval" / "lists" / "rain100L_bsd400_overlap.txt"
        self._rain_overlap: set[str] = read_name_list(_ov) if _ov.exists() else set()
        self.log = get_logger("train", run_dir=run_dir)

        # Optional frozen teacher for response distillation. Absent by default,
        # and every baseline in this project asserts it stays absent -- a
        # baseline that quietly gained a teacher term would invalidate every
        # delta measured against it.
        dcfg = cfg.get("distill") or {}
        self.teacher = None
        self.kd_weight = float(dcfg.get("weight", 0.0))
        # Optional schedule on the distillation weights (S45/S46). "linear" ramps
        # BOTH the response and the feature KD weight from their configured value at
        # iteration 0 to `to` x that value at total_iters, so the student can finish
        # on ground truth alone. Tests whether continued teacher-matching caps the
        # student. Absent -> constant weights, byte-identical.
        _ws = dcfg.get("weight_schedule")
        self.kd_schedule = None
        if _ws:
            if _ws.get("kind") != "linear":
                raise ValueError("distill.weight_schedule.kind must be 'linear', "
                                 f"got {_ws.get('kind')!r}")
            _to = float(_ws.get("to", 0.0))
            if not 0.0 <= _to <= 1.0:
                raise ValueError(f"distill.weight_schedule.to must be in [0, 1], got {_to}")
            self.kd_schedule = ("linear", _to)
        self._kd_scale_last = 1.0
        self._kd_last = 0.0
        # cached_teacher (see reports/kd_feature_multitask/plan_cached_teacher.md):
        # response/latent_pre come pre-computed from CachedTeacherDataset
        # instead of a live forward pass -- the live teacher (a full fp32
        # forward through a 28.78M-param model with FFT ops, ~78% of a
        # step's wall-clock time per profile_step_cost.py) is never loaded
        # in this mode. Mutually exclusive with a live teacher_task/teacher
        # below: exactly one source of response/latent_pre per run.
        self.use_cached_teacher = bool(dcfg.get("use_cached_teacher", False))
        # Frequency-domain term (F7): asks the student to match the teacher's
        # SPECTRUM, not just its pixels. Zero weight = absent, and the baselines
        # assert it stays zero.
        self.freq_weight = float(dcfg.get("freq_weight", 0.0))
        self.freq_mode = dcfg.get("freq_mode", "magnitude")
        self._freq_last = 0.0
        # `teacher_task` (portable) or `teacher` (explicit path, for a one-off).
        # The task form is preferred: an absolute path in a tracked config is
        # one machine's, which is the rule configs/paths.yaml opens with.
        teacher_path = None
        if dcfg.get("teacher_task"):
            from src.utils.config import teacher_checkpoint
            teacher_path = teacher_checkpoint(dcfg["teacher_task"])
        elif dcfg.get("teacher"):
            teacher_path = Path(dcfg["teacher"])
        if teacher_path is not None and self.use_cached_teacher:
            raise ValueError(
                "distill.teacher_task/teacher AND distill.use_cached_teacher "
                "are both set -- exactly one source of response/latent_pre "
                "is allowed per run, not both.")
        has_teacher_source = teacher_path is not None or self.use_cached_teacher
        if self.freq_weight > 0 and not has_teacher_source:
            raise ValueError(
                "distill.freq_weight is set without a teacher; the "
                "frequency term compares against the TEACHER's spectrum and "
                "has nothing to compare to without one.")
        if self.freq_weight > 0 and self.use_cached_teacher:
            raise ValueError(
                "distill.freq_weight requires a live teacher (it needs the "
                "response at fp32, computed on demand) -- not supported with "
                "use_cached_teacher, which only caches response+latent_pre.")
        if has_teacher_source:
            if self.kd_weight <= 0:
                raise ValueError(
                    "a distillation teacher/cache is configured but "
                    "distill.weight is not positive; that would load one "
                    "and ignore it.")
        self._primary_teacher_path = teacher_path
        self._teacher_kind = str(dcfg.get("teacher_kind", "adair")).lower()
        if teacher_path is not None:
            # A teacher may now be EITHER AdaIR (FrozenTeacher) or one of our own
            # trained students (FrozenStudentTeacher) -- distilling from a deployable
            # 16.6M student that already beats AdaIR on dehaze is a different, and
            # structurally better-matched, target. Chosen by `distill.teacher_kind`,
            # defaulting to adair so every existing arm is byte-identical.
            _kind = str(dcfg.get("teacher_kind", "adair")).lower()
            if _kind == "student":
                from src.models.student_teacher import load_student_teacher
                self.teacher = load_student_teacher(teacher_path, device=device)
            elif _kind == "adair":
                from src.models.teacher_wrapper import load_teacher
                self.teacher = load_teacher(teacher_path, device=device)
            else:
                raise ValueError(
                    f"distill.teacher_kind must be adair or student, got {_kind!r}")
            self.log.info(f"teacher: {teacher_path.name} "
                          f"(frozen, eval) | kd weight {self.kd_weight}")
        elif self.use_cached_teacher:
            self.log.info(
                f"teacher: CACHED (no live model loaded) | kd weight {self.kd_weight}")

        # Feature-level distillation on the teacher's internal `latent_pre`
        # bottleneck, not final-output pixels (kd_feature experiment — see
        # reports/kd_feature/plan.md). Zero weight = absent, same discipline
        # as freq_weight; every existing baseline/kd_freq config leaves this
        # unset and is therefore byte-identical to before this was added.
        self.feat_weight = float(dcfg.get("feat_weight", 0.0))
        self._feat_last = 0.0
        # Element-wise distance for the feature term. Every arm through S47 used
        # plain L1, mean |A(h_S) - z_T|. "charbonnier" swaps in sqrt(d^2 + eps^2),
        # the same form as the GT and response criterion. Its eps is separate from
        # loss.eps: latent_pre residuals end S11 at mean |d| ~1.4, about 1000x the
        # pixel residuals loss.eps = 1e-3 was chosen for, and at eps << |d| the two
        # distances are the same to within eps per element. Absent -> "l1", which is
        # byte-identical to before.
        self.feat_loss = str(dcfg.get("feat_loss", "l1")).lower()
        self.feat_eps = float(dcfg.get("feat_eps", 1e-3))
        if self.feat_loss not in ("l1", "charbonnier"):
            raise ValueError("distill.feat_loss must be 'l1' or 'charbonnier', "
                             f"got {self.feat_loss!r}")
        if self.feat_eps <= 0:
            raise ValueError(f"distill.feat_eps must be > 0, got {self.feat_eps}")
        if self.feat_weight <= 0 and ("feat_loss" in dcfg or "feat_eps" in dcfg):
            raise ValueError("distill.feat_loss/feat_eps is set but feat_weight is 0: "
                             "there is no feature term for it to change.")
        if "feat_eps" in dcfg and self.feat_loss != "charbonnier":
            raise ValueError("distill.feat_eps only applies to feat_loss: charbonnier; "
                             "under L1 it would be ignored.")
        # Task-selective KD (reports/kd_lit_review/review.md). None => KD
        # applies to every sample, the previous behaviour. A list of task
        # names restricts BOTH KD terms to those tasks' samples; the task
        # loss still covers the whole batch.
        from src.data.build import TASK_IDS
        kd_tasks = dcfg.get("kd_tasks")
        if kd_tasks is None:
            self.kd_task_ids = None
        else:
            unknown = set(kd_tasks) - set(TASK_IDS)
            if unknown:
                raise ValueError(
                    f"distill.kd_tasks has unknown task(s) {sorted(unknown)}; "
                    f"expected a subset of {sorted(TASK_IDS)}")
            if not kd_tasks:
                raise ValueError(
                    "distill.kd_tasks is an empty list -- that would disable "
                    "KD entirely and silently. Omit the key instead.")
            self.kd_task_ids = sorted(TASK_IDS[t] for t in kd_tasks)
            self.log.info(
                f"task-selective KD: teacher terms apply ONLY to "
                f"{sorted(kd_tasks)} (task ids {self.kd_task_ids}); "
                f"task loss still covers all samples")
        # Per-task teacher routing (S41). Some tasks' samples take their RESPONSE
        # target from a different teacher -- e.g. dehaze from the dehaze specialist,
        # which beats the all-in-one by +1.259 dB on clean SOTS. The primary
        # (`self.teacher`) still supplies the response target for unrouted tasks AND
        # the feature (latent_pre) target for EVERY sample: whether two teachers'
        # latent spaces are compatible is unmeasured, and one adapter fitting two
        # targets would confound the arm. So only `soft[m]` changes, per sample; the
        # kd_mask path, per-sample weighting and feature KD are untouched.
        # Absent -> no routing, the extra step is skipped, byte-identical.
        self.task_teachers: dict[int, torch.nn.Module] = {}
        self._task_names = {v: k for k, v in TASK_IDS.items()}
        self._route_gap_last: dict[int, float] = {}
        self._route_logged = False
        _route = dcfg.get("teacher_by_task") or {}
        if _route:
            if self.use_cached_teacher:
                raise ValueError("distill.teacher_by_task cannot be combined with "
                                 "use_cached_teacher: the cache holds the all-in-one "
                                 "teacher's responses only.")
            if self.teacher is None:
                raise ValueError("distill.teacher_by_task needs a primary teacher "
                                 "(distill.teacher_task) for unrouted tasks and for "
                                 "the feature term.")
            if self._teacher_kind != "adair":
                raise ValueError("distill.teacher_by_task supports AdaIR teachers only "
                                 f"(teacher_kind={self._teacher_kind!r}).")
            if not bool((cfg.get("data") or {}).get("mixed_task", False)):
                raise ValueError("distill.teacher_by_task requires data.mixed_task: "
                                 "routing needs each sample's task id.")
            unknown = set(_route) - set(TASK_IDS)
            if unknown:
                raise ValueError(f"distill.teacher_by_task has unknown task(s) "
                                 f"{sorted(unknown)}; expected {sorted(TASK_IDS)}")
            if self.kd_task_ids is not None:
                excluded = sorted(t for t in _route if TASK_IDS[t] not in self.kd_task_ids)
                if excluded:
                    raise ValueError(f"distill.teacher_by_task routes {excluded} but "
                                     "distill.kd_tasks excludes them: that teacher would "
                                     "be loaded and never used.")
            from src.utils.config import teacher_checkpoint
            from src.models.teacher_wrapper import load_teacher
            _loaded: dict[Path, torch.nn.Module] = {}
            for task, key in sorted(_route.items()):
                path = teacher_checkpoint(key)
                if self._primary_teacher_path is not None and \
                        Path(path).resolve() == Path(self._primary_teacher_path).resolve():
                    raise ValueError(f"distill.teacher_by_task[{task!r}] = {key!r} resolves "
                                     "to the primary teacher -- routing would do nothing.")
                if path not in _loaded:
                    _loaded[path] = load_teacher(path, device=device)
                self.task_teachers[TASK_IDS[task]] = _loaded[path]
                self.log.info(f"teacher routing: {task} response KD from {Path(path).name}; "
                              "feature KD stays on the primary")
            if self.freq_weight > 0:
                self.log.warning("distill.freq_weight with teacher_by_task: the spectrum "
                                 "term will compare routed samples against the routed "
                                 "teacher's spectrum.")
        self.adapter = None
        self._student_middle_capture: torch.Tensor | None = None
        if self.feat_weight > 0:
            if not has_teacher_source:
                raise ValueError(
                    "distill.feat_weight is set without a teacher; the "
                    "feature term compares against the TEACHER's latent_pre "
                    "and has nothing to compare to without one.")
            from src.models.feature_adapter import FeatureAdapter
            # Architecture lives under cfg["model"] in the resolved config
            # (build_config() in train.py merges geometry + norm there),
            # NOT cfg["arch"] — that key only exists in the raw per-arm YAML
            # before _apply_yaml_overrides folds it in.
            model_cfg = cfg.get("model", {})
            width = model_cfg.get("width")
            enc_blk_nums = model_cfg.get("enc_blk_nums")
            if not width or not enc_blk_nums:
                raise ValueError(
                    "distill.feat_weight requires model.width and "
                    "model.enc_blk_nums to compute the student's middle_blks "
                    "channel count and downsample depth.")
            student_channels = width * (2 ** len(enc_blk_nums))
            student_downsamples = len(enc_blk_nums)
            # AdaIR's fixed, released architecture: dim=48, 3 downsamples to
            # `self.latent` — not derived from config, because the teacher's
            # architecture is frozen and never varies across arms.
            # AdaIR is fixed at dim=48 / 3 downsamples, but a student-teacher has its
            # own geometry -- read it off the loaded teacher when it advertises one,
            # so the adapter is sized correctly for any teacher we ever train.
            teacher_channels = getattr(self.teacher, "latent_channels", 384)
            teacher_downsamples = getattr(self.teacher, "latent_downsamples", 3)
            scale_factor = (2 ** student_downsamples) / (2 ** teacher_downsamples)
            self.adapter = FeatureAdapter(
                in_channels=student_channels, out_channels=teacher_channels,
                scale_factor=scale_factor).to(device)
            self._middle_hook_handle = self.model.middle_blks.register_forward_hook(
                self._capture_student_middle)
            self.log.info(
                f"feature KD: student middle_blks {student_channels}ch "
                f"@ 1/{2**student_downsamples} -> teacher latent_pre "
                f"{teacher_channels}ch @ 1/{2**teacher_downsamples} "
                f"(scale_factor={scale_factor}) | feat weight {self.feat_weight} | "
                f"distance {self.feat_loss}"
                + (f" (eps {self.feat_eps})" if self.feat_loss == "charbonnier" else ""))

        # Encoder / skip feature KD (E1, reports/encoder_blocks/STATE_2026-09-28.md).
        # The bottleneck term above never reaches the encoder's own features, and the
        # encoder's gradient is 84-92 % dehaze (reports/encoder_blocks/grad_shares_*.json)
        # while the teacher does its routing at encoder_level1. Each pair matches one
        # student encoder stage OUTPUT (= the skip it stores) to one teacher encoder
        # module output through a training-only 1x1 adapter. Absent -> nothing is
        # registered and the step is byte-identical.
        self.enc_feat_pairs: list[dict] = []
        self.enc_adapters = None
        self._enc_capture: dict[str, torch.Tensor] = {}
        self._enc_teacher_capture: dict[str, torch.Tensor] = {}
        self._encfeat_last = 0.0
        _ef = dcfg.get("enc_feat")
        if _ef:
            self._setup_enc_feat(_ef, cfg, device)

        # Degradation-conditioning auxiliary loss (kd_feature_multitask — see
        # reports/kd_feature_multitask/plan.md): cross-entropy between the
        # student's OWN degradation-head prediction and ground-truth task id.
        # `_provenance["task"]` already flows through the multi-task loader
        # unused (see the loop below) — no new data-pipeline work. Additive
        # to the existing losses, never a replacement; zero weight = absent,
        # same discipline as feat_weight/freq_weight.
        #
        # Works unchanged with EITHER head variant -- both set
        # `model.last_degradation_logits`, this loss only reads that
        # attribute and doesn't care which one populated it. `degradation_head`
        # is the retired v1 design (cond_regression.md, modulates middle_blks
        # -- regressed); `decoder_degradation_head` is v2
        # (plan_v2_decoder_film.md, modulates the decoder instead).
        self.aux_weight = float(dcfg.get("aux_weight", 0.0))
        self._aux_last = 0.0
        # DFMG DFC-supervision term (reports/dfmg_novelty.md). Self-supervised:
        # the target is computed from (degraded, clean) with the SAME Plancherel
        # identity the block uses, so it needs no teacher and no FFT. Zero weight
        # = absent, same discipline as feat_weight/freq_weight/aux_weight.
        # NB: read from cfg["loss"], NOT a top-level "dfmg" key -- build_config()
        # only carries a fixed set of top-level sections and silently DROPS
        # unknown ones (measured: a top-level dfmg: block never reached the
        # trainer, so the DFC term was inert for the whole B0V3-DFMG-V2 run).
        self.dfc_weight = float(cfg.get("loss", {}).get("dfc_weight", 0.0))
        # Low-frequency reconstruction term. 75% of the measured derain gap to the
        # teacher lives in the two lowest radial bands, but a pixel loss weights every
        # frequency equally. This adds the same criterion on a low-passed pair, so the
        # objective sees the band the gap is actually in. Training-only: the blur is a
        # fixed buffer and never enters the exported graph.
        self.lf_weight = float(cfg.get("loss", {}).get("lf_weight", 0.0))

        # Per-sample global-mean penalty. Charbonnier targets the conditional
        # median and is indifferent to the global mean; PSNR punishes it. On
        # dehaze that gap is worth 2.29 dB and carries ~80% of our cross-seed
        # variance (reports/dehaze_instability.md). Weight 0 leaves the loss
        # byte-identical.
        self.mean_weight = float(cfg.get("loss", {}).get("mean_weight", 0.0))
        self._mean_last = 0.0

        # Frequency-weighted spectral loss against the CLEAN target (S39). Distinct
        # from `distill.freq_weight`, which matches the TEACHER's spectrum and needs a
        # live teacher: this compares to ground truth, so it works with or without a
        # teacher and is not gated by the teacher-required checks above. Training-only
        # -- the FFT never enters the exported graph. Weight 0 = absent, byte-identical.
        # See src/losses/frequency.py::weighted_spectrum_loss for why a WEIGHTED
        # spectral term is not Parseval-redundant with the pixel loss.
        _l = cfg.get("loss", {})
        self.hf_spec_weight = float(_l.get("hf_spec_weight", 0.0))
        self.hf_spec_weighting = str(_l.get("hf_spec_weighting", "focal"))
        self.hf_spec_alpha = float(_l.get("hf_spec_alpha", 1.0))
        self.hf_spec_mode = str(_l.get("hf_spec_mode", "complex"))
        if self.hf_spec_weight < 0:
            raise ValueError(f"loss.hf_spec_weight must be >= 0, got {self.hf_spec_weight}")
        if self.hf_spec_weighting not in ("focal", "radial"):
            raise ValueError("loss.hf_spec_weighting must be 'focal' or 'radial', "
                             f"got {self.hf_spec_weighting!r}")
        if self.hf_spec_mode not in ("complex", "magnitude"):
            raise ValueError("loss.hf_spec_mode must be 'complex' or 'magnitude', "
                             f"got {self.hf_spec_mode!r}")
        self._hf_spec_last = 0.0

        # Wavelet-subband loss against the CLEAN target (S47). Adds weight to the
        # orthonormal-Haar subbands where reports/residual_localisation/results.md
        # located the derain gap: vertical detail at levels 1-3, on rain-covered
        # pixels, derain samples only. Training-only; weight 0 = absent, byte-identical.
        self.wav_weight = float(_l.get("wav_weight", 0.0))
        self.wav_bands = list(_l.get("wav_bands", ["L1V", "L2V", "L3V"]))
        _wmt = _l.get("wav_mask_thresh", 8 / 255)
        self.wav_mask_thresh = None if _wmt is None else float(_wmt)
        _wtasks = _l.get("wav_tasks", ["derain"])
        self.wav_task_ids = None
        self._wav_last = 0.0
        if self.wav_weight < 0:
            raise ValueError(f"loss.wav_weight must be >= 0, got {self.wav_weight}")
        if self.wav_weight > 0:
            from src.data.build import TASK_IDS
            from src.losses.wavelet import parse_bands
            parse_bands(self.wav_bands)
            _unknown = set(_wtasks) - set(TASK_IDS)
            if _unknown or not _wtasks:
                raise ValueError(f"loss.wav_tasks must be a non-empty subset of "
                                 f"{sorted(TASK_IDS)}, got {_wtasks!r}")
            self.wav_task_ids = sorted(TASK_IDS[t] for t in _wtasks)
            self.log.info(f"wavelet-subband loss: weight {self.wav_weight} on {self.wav_bands} "
                          f"for {sorted(_wtasks)}, mask threshold {self.wav_mask_thresh}")

        # FOLD-Net per-path teacher-forced targets (reports/field_layer/v3/ARCH_DESIGN.md s.3; THEORY Alg. 1-lite).
        # From the teacher output already computed for response KD, closed-form field targets (a*, d*) and a
        # layer target L* are built; l_F scores the student FIELD against the target layer and l_L the student
        # LAYER against the target field, so neither path is rewarded for the other's job (P6a). Weight anneals
        # linearly from loss.fold_path_weight to 0 at loss.fold_path_anneal. Weight 0 = absent, byte-identical.
        self.fold_path_weight = float(_l.get("fold_path_weight", 0.0))
        self.fold_path_anneal = int(_l.get("fold_path_anneal", 20000))
        self._foldpath_last = 0.0
        if self.fold_path_weight < 0:
            raise ValueError(f"loss.fold_path_weight must be >= 0, got {self.fold_path_weight}")
        if self.fold_path_weight > 0:
            if self.fold_path_anneal <= 0:
                raise ValueError(f"loss.fold_path_anneal must be > 0, got {self.fold_path_anneal}")
            if not hasattr(self.model, "paths") or not hasattr(self.model, "a_min"):
                raise ValueError("loss.fold_path_weight needs a FOLD-Net model (arch: fold)")
            if self.kd_weight <= 0:
                raise ValueError("loss.fold_path_weight needs the teacher (distill.weight > 0): "
                                 "the per-path targets are built from its output")
            if self.kd_task_ids is not None:
                raise ValueError("loss.fold_path_weight with distill.kd_tasks is not supported")
            self.log.info(f"FOLD per-path targets: weight {self.fold_path_weight} -> 0 by "
                          f"{self.fold_path_anneal}")

        # Per-task weight on the GT reconstruction term. Distinct from
        # data.task_weights, which is a SAMPLER weight -- this one leaves batch
        # composition byte-identical and changes only the reduction. Absent or
        # all-1.0 reproduces the unweighted loss exactly.
        self.loss_task_weights = None
        _ltw = (cfg.get("loss", {}) or {}).get("task_weights")
        if _ltw:
            from src.data.build import TASK_IDS
            _unknown = set(_ltw) - set(TASK_IDS)
            if _unknown:
                raise ValueError(
                    f"loss.task_weights names unknown task(s) {sorted(_unknown)}; "
                    f"expected a subset of {sorted(TASK_IDS)}")
            self.loss_task_weights = {TASK_IDS[k]: float(v)
                                      for k, v in _ltw.items()}
            self.log.info("per-task GT loss weights: %s",
                     {k: float(v) for k, v in _ltw.items()})
        # Deep supervision for the progressive cascade: stage t is supervised against
        # the target LOW-PASSED at cutoff t, so early stages are asked only for the
        # coarse image and later stages for progressively finer detail. Coarse-to-fine
        # is the order both our error spectrum (75% of the derain gap in the two lowest
        # bands) and the wavelet literature support. Training-only.
        self.prog_weight = float(cfg.get("loss", {}).get("prog_weight", 0.0))
        self._prog_last = 0.0
        self._lf_last = 0.0
        self._lf_blur = None
        self._dfc_last = 0.0
        if (self.aux_weight > 0
                and getattr(self.model, "degradation_head", None) is None
                and getattr(self.model, "decoder_degradation_head", None) is None
                and getattr(self.model, "task_film", None) is None
                and getattr(self.model, "task_encoder", None) is None):
            raise ValueError(
                "distill.aux_weight is set but the model was not built with "
                "use_degradation_head=True, use_decoder_degradation_head=True "
                "use_task_film=True or task_cond=True; "
                "there is no degradation head to train against it.")

        # Optional MLflow logging -- best-effort, see src/utils/tracking.py for
        # why every call there is wrapped and can never fail a training run.
        # git_commit.txt / seed.txt already exist: create_run_dir() writes them
        # before the Trainer is constructed.
        from src.utils.tracking import RunTracker
        self.tracker = RunTracker(cfg, self.run_dir, self.log)
        commit_f = self.run_dir / "git_commit.txt"
        seed_f = self.run_dir / "seed.txt"
        self.tracker.log_start(
            cfg,
            commit_f.read_text(encoding="utf-8").strip() if commit_f.exists() else None,
            int(seed_f.read_text(encoding="utf-8").strip()) if seed_f.exists() else None)

        opt_cfg = cfg.get("optim", {})
        wd = opt_cfg.get("weight_decay", 1e-4)
        # The residual scales (NAFBlock.beta/gamma) already get `wd` like every
        # other parameter. `residual_weight_decay` splits them into their own
        # group so they can be decayed HARDER — they are the parameters that
        # gate how much each block adds to the residual stream, so they are the
        # direct lever on F6's growth mechanism. Opt-in: absent, behaviour is
        # byte-identical to a single group.
        res_wd = opt_cfg.get("residual_weight_decay")
        if res_wd is None:
            params = self.model.parameters()
        else:
            residual, rest = [], []
            for name, p in self.model.named_parameters():
                (residual if name.endswith((".beta", ".gamma")) else rest).append(p)
            if not residual:
                raise ValueError(
                    "residual_weight_decay set but no .beta/.gamma parameters "
                    "found — the model does not use residual scaling.")
            params = [{"params": rest, "weight_decay": wd},
                      {"params": residual, "weight_decay": res_wd}]
            self.log.info(
                f"residual scales in own group: {len(residual)} params, "
                f"weight_decay {res_wd} (rest: {wd})")
        if self.adapter is not None:
            # The adapter is trained jointly with the student via the feature
            # KD loss and is training-time only — never part of the exported
            # student graph (see src/models/feature_adapter.py), so it needs
            # to be in the optimizer but nowhere else downstream of this.
            adapter_group = {"params": self.adapter.parameters(), "weight_decay": wd}
            params = (params + [adapter_group]) if isinstance(params, list) \
                else [{"params": params, "weight_decay": wd}, adapter_group]
        if self.enc_adapters is not None:
            # Same treatment as the bottleneck adapter: training-only, optimised
            # jointly, never exported.
            enc_group = {"params": self.enc_adapters.parameters(), "weight_decay": wd}
            params = (params + [enc_group]) if isinstance(params, list) \
                else [{"params": params, "weight_decay": wd}, enc_group]
        # The PAFB cutoff heads get their own, far smaller epsilon. Their
        # gradients measure 1e-12..1e-9 because the block is gated by
        # para1_init=1e-3, and AdamW's default eps=1e-8 then dominates
        # sqrt(v): the update degenerates to lr*m/eps and the head learns up
        # to 10,000x slower than the rest of the network. Measured, not
        # inferred -- see the header of scripts (fix_adam_eps) and
        # reports/pafb_legalisation.md. This changes no parameter and no
        # initialisation; it only stops the optimiser from suppressing the one
        # head both PAFB arms exist to train. Matches nothing in any other arm.
        _eps = float(opt_cfg.get("eps", 1e-8))
        _rate_named = [(n, p) for n, p in self.model.named_parameters()
                       if p.requires_grad and "pafb" in n and ".rate." in n]
        if _rate_named:
            # `params` may ALREADY be a list of groups here -- feature KD
            # appends an adapter group above -- so pull the rate tensors OUT of
            # whatever groups exist rather than assuming a single blob. The
            # first version guarded on `not isinstance(params, list)` and was
            # therefore a silent no-op on exactly the arms it was written for,
            # because both PAFB arms run feature KD.
            _rate_ids = {id(p) for _, p in _rate_named}
            if isinstance(params, list):
                _groups = []
                for _g in params:
                    _kept = [p for p in _g["params"] if id(p) not in _rate_ids]
                    if _kept:
                        _ng = dict(_g); _ng["params"] = _kept
                        _ng.setdefault("eps", _eps); _groups.append(_ng)
            else:
                _groups = [{"params": [p for p in params
                                       if id(p) not in _rate_ids],
                            "weight_decay": wd, "eps": _eps}]
            _groups.append({"params": [p for _, p in _rate_named],
                            "weight_decay": wd, "eps": 1e-16})
            params = _groups
            self.log.info(
                "PAFB cutoff heads: %d params in their own AdamW group with "
                "eps=1e-16 (default %g would suppress gradients of 1e-12..1e-9 "
                "by up to 10,000x)", len(_rate_named), _eps)

        self.optimizer = torch.optim.AdamW(
            params,
            lr=opt_cfg.get("lr", 1e-3),
            weight_decay=wd,
            eps=_eps,
            betas=tuple(opt_cfg.get("betas", (0.9, 0.9))))
        self.grad_clip = opt_cfg.get("grad_clip")

        sch = cfg.get("schedule", {})
        self.total_iters = sch.get("total_iters", 50_000)
        self.warmup_iters = sch.get("warmup_iters", 2_000)
        self.min_lr = sch.get("min_lr", 1e-6)
        self.base_lr = opt_cfg.get("lr", 1e-3)

        tr = cfg.get("train", {})
        # Micro-batches accumulated per optimizer step. Effective batch is
        # data.batch_size * accum_steps; see findings F8.
        self.accum_steps = max(1, int(tr.get("accum_steps", 1)))
        # Per-step diagnostic trace. val_every (5000) is far too coarse to see a
        # divergence onset: B0 died between two validation points having logged
        # only "clip 1/5000", which says a single step spiked to 6.5e7 but not
        # when, nor what the loss was doing around it. 0 disables.
        self.trace_every = int(tr.get("trace_every", 0))
        self._trace_fh = None
        # When the gradient norm exceeds this, dump the exact micro-batches that
        # produced it. Reconstructing them from the seed offline is fragile —
        # model init and RNG restore both consume the global stream — so the
        # batch is caught in the act instead. 0 disables.
        self.spike_dump = float(tr.get("spike_dump_threshold", 0.0))
        self._recent: list = []
        self.amp = tr.get("amp", True)
        self.val_every = tr.get("val_every", 2_000)
        self.ckpt_every = tr.get("ckpt_every", 2_000)
        self.ema = EMA(self.model, tr.get("ema_decay", 0.999))
        self.criterion = build_loss(cfg.get("loss", {"name": "charbonnier"}))
        # The GT reconstruction term may use a different criterion from the rest.
        # `self.criterion` is SHARED by the GT term, the KD response term, the
        # low-pass term and the fp32 recheck, so changing `loss.name` alone would
        # also change what the student is pulled toward the teacher with. The
        # objective study needs "MSE on ground truth, KD unchanged", which is only a
        # one-variable change if the two can differ. Absent -> the SAME object, so
        # every existing config is byte-identical.
        _gt = cfg.get("loss", {}).get("gt_name")
        self.gt_criterion = (build_loss({**cfg.get("loss", {}), "name": _gt})
                             if _gt else self.criterion)
        # Continuation runs (S43-S46) start from trained WEIGHTS with a FRESH
        # optimizer and schedule. Distinct from --resume: load_checkpoint restores
        # optimizer state, iteration and RNG, so it continues the OLD cosine, which
        # had already decayed to min_lr. A continuation needs iteration 0 so its own
        # warmup + cosine runs. If a continuation is itself resumed later,
        # load_checkpoint replaces everything set here, which is the right order.
        self.init_from = tr.get("init_from")
        if self.init_from:
            self._init_from_weights(Path(self.init_from), str(tr.get("init_weights", "ema")))
        self.state = TrainState()

    def _init_from_weights(self, path: Path, which: str) -> None:
        """Load one weight set into the model and restart EMA from it.

        Every floating-point entry of the model must be present in the checkpoint;
        a partial load would silently leave some layers at initialisation. Weights
        are copied into the existing parameters in place, so the optimizer (built
        above, never stepped) keeps valid references and starts with no momentum.
        EMA is rebuilt from the loaded model, so model and EMA start identical.
        """
        if which not in ("ema", "model"):
            raise ValueError(f"train.init_weights must be 'ema' or 'model', got {which!r}")
        # A relative path resolves against the repo root, so an arm config can name
        # `weights_stable/students/<name>.pth` (a gitignored, machine-local link)
        # instead of carrying one machine's absolute path -- which the rule in
        # configs/paths.yaml forbids and tests/test_frequency_loss.py enforces.
        if not path.is_absolute():
            from src.utils.config import REPO_ROOT
            path = REPO_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"train.init_from checkpoint not found: {path}")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if not ck.get(which):
            raise KeyError(f"{path} has no {which!r} weights (keys: {sorted(ck)})")
        sd = ck[which]
        cur = self.model.state_dict()
        floats = {k for k, v in cur.items() if v.is_floating_point()}
        missing, unexpected = sorted(floats - set(sd)), sorted(set(sd) - set(cur))
        if missing or unexpected:
            raise RuntimeError(f"{path.name}[{which}] does not match the model: "
                               f"{len(missing)} missing, {len(unexpected)} unexpected "
                               f"(missing[:3]={missing[:3]}, unexpected[:3]={unexpected[:3]})")
        self.model.load_state_dict(
            {**cur, **{k: v.to(device=cur[k].device, dtype=cur[k].dtype) for k, v in sd.items()}},
            strict=True)
        self.ema = EMA(self.model, self.ema.decay)
        self.log.info(f"init_from {path} [{which}] at iteration {ck.get('iteration')}: "
                      f"{len(floats)} tensors loaded, fresh optimizer, EMA restarted")

    @torch.no_grad()
    def _route_teacher_targets(self, soft, degraded, provenance):
        """Overwrite each routed task's rows of the response target with its teacher.

        Returns a new tensor; the primary's `soft` is not modified in place. Each
        routed teacher runs only on its own task's samples, in fp32 outside
        autocast (AdaIR's FFT has no bf16 kernel). Records the mean L1 gap between
        the routed and primary targets per task: ~0 would mean the arm changes
        nothing, which the smoke preflight checks for.
        """
        if not (isinstance(provenance, dict) and "task" in provenance):
            raise RuntimeError("teacher routing needs provenance['task'] on every batch")
        tids = provenance["task"].to(soft.device, non_blocking=True)
        out = soft.clone()
        gaps: dict[int, float] = {}
        for tid, teacher in self.task_teachers.items():
            m = tids == tid
            if not bool(m.any()):
                continue
            with torch.autocast("cuda", enabled=False):
                routed = teacher(degraded[m].float())
            gaps[tid] = float((routed - soft[m]).abs().mean())
            out[m] = routed.to(out.dtype)
        self._route_gap_last = gaps
        if gaps and not self._route_logged:
            self.log.info("teacher routing active: mean |routed - primary| = " + ", ".join(
                f"{self._task_names[t]} {g:.5f}" for t, g in gaps.items()))
            self._route_logged = True
        return out

    def _feat_distance(self, adapted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-element feature-KD distance; the caller masks and reduces it.

        L1 is kept as the exact expression every earlier arm ran, so the default
        stays byte-identical. Charbonnier matches CharbonnierLoss before its mean.
        """
        if self.feat_loss == "charbonnier":
            return torch.sqrt((adapted - target) ** 2 + self.feat_eps * self.feat_eps)
        return torch.abs(adapted - target)

    def _kd_scale(self, it: int) -> float:
        """Multiplier on both KD weights at optimizer step `it` (1.0 when unscheduled)."""
        if self.kd_schedule is None:
            return 1.0
        _, to = self.kd_schedule
        progress = min(1.0, max(0.0, it / max(1, self.total_iters)))
        return 1.0 + (to - 1.0) * progress

    def _gt_loss(self, pred, clean, provenance):
        """GT reconstruction loss, optionally re-weighted per task.

        Weighted mean over samples: sum_t w_t*n_t*mean_t / sum_t w_t*n_t.
        Normalising by sum(w*n) and NOT by B keeps the overall loss scale --
        and so the effective learning rate -- unchanged when a weight is
        raised, so the arm isolates re-balancing rather than confounding it
        with a step-size change. With every weight 1.0 this is arithmetically
        identical to criterion(pred, clean); with no weights configured it IS
        that call.
        """
        if self.loss_task_weights is None:
            return self.gt_criterion(pred, clean)
        if not (isinstance(provenance, dict) and "task" in provenance):
            # Single-task loaders carry a sigma, not a task id. Nothing to
            # weight; fall through rather than guess.
            return self.gt_criterion(pred, clean)
        tids = provenance["task"].to(pred.device, non_blocking=True)
        num = pred.sum() * 0.0     # keeps dtype/device and the graph alive
        den = 0.0
        for _t, _w in self.loss_task_weights.items():
            m = (tids == _t)
            n = int(m.sum())
            if n == 0:
                continue
            num = num + _w * n * self.gt_criterion(pred[m], clean[m])
            den += _w * n
        if den == 0.0:
            return self.gt_criterion(pred, clean)
        return num / den

    def _lr_at(self, it: int) -> float:
        """Linear warmup then cosine decay."""
        import math
        if it < self.warmup_iters:
            return self.base_lr * (it + 1) / max(1, self.warmup_iters)
        progress = (it - self.warmup_iters) / max(1, self.total_iters - self.warmup_iters)
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return self.min_lr + (self.base_lr - self.min_lr) * cos

    def _clamp_stats(self) -> dict[str, float]:
        """Fraction of forwards in which a clamp actually engaged.

        Rare engagement means the bound is insurance. Frequent engagement means
        it is silently reshaping normal training, and the bound is too tight —
        which would trade a divergence for a quality regression.
        """
        # Reported PER SITE. The two clamps guard different failure modes at
        # opposite ends of the network -- affine_clamp at full resolution (F9,
        # dec3) and layernorm_clamp deep in the encoder (F10, enc3) -- so
        # summing them would let a rising deep-stage rate hide inside a
        # full-resolution rate that is already percent-scale (F12).
        #
        # The unprefixed keys stay on the full-resolution clamp so history.json
        # from B0-denoise and from B0-v2 remain directly comparable, and
        # scripts/trend_test.py keeps reading both without a special case.
        groups = (("clamp", AffineClampNorm2d), ("deep_clamp", LayerNorm2dClamp))
        out: dict[str, float] = {}
        for prefix, cls in groups:
            mods = [m for m in self.model.modules() if isinstance(m, cls)]
            fwd = sum(getattr(m, "forwards", 0) for m in mods)
            if not fwd:
                continue
            eng = sum(getattr(m, "engaged", 0) for m in mods)
            els = sum(getattr(m, "elements_clamped", 0) for m in mods)
            mag = max((getattr(m, "max_preclamp", 0.0) for m in mods), default=0.0)
            for m in mods:          # reset each interval
                reset_clamp_engagement(m)
            out[f"{prefix}_engage_rate"] = eng / fwd
            out[f"{prefix}_elements"] = els
            out[f"{prefix}_max_preclamp"] = mag
        return out

    def _trace(self, it: int, lr: float, loss: float, gn: float) -> None:
        """Append one CSV row of per-step diagnostics.

        Flushed every row: this exists to survive the crash it is diagnosing, so
        buffered output would defeat the purpose.
        """
        if self._trace_fh is None:
            path = self.run_dir / "trace.csv"
            new = not path.exists()
            self._trace_fh = path.open("a", encoding="utf-8")
            if new:
                self._trace_fh.write("iteration,lr,loss,grad_norm\n")
        self._trace_fh.write(f"{it},{lr:.8g},{loss:.8g},{gn:.8g}\n")
        self._trace_fh.flush()

    def _fp32_recheck(self, gn_amp: float) -> float:
        """Recompute the current step's gradient in fp32 and return its norm.

        The decisive precision test: same model state, same batch, same loss —
        only the arithmetic precision differs. Running it inline rather than as
        a separate job matters, because changing AMP at the start of a resumed
        run forks the trajectory and the model never reaches the same state.

        Parameters are fp32 already (AMP only autocasts ops), so disabling
        autocast gives a genuine fp32 backward. The live gradients are saved and
        restored, so this observes without perturbing training.
        """
        # Save the gradients of EVERY optimised parameter (student + KD adapters):
        # zero_grad below clears them all, and restoring only the student's used to
        # wipe the adapters' gradients for the step (reports/pipeline_review, finding 5).
        trained = [p for g in self.optimizer.param_groups for p in g["params"]]
        saved = [(p.grad.detach().clone() if p.grad is not None else None) for p in trained]

        def gt_grad_norm(use_amp: bool) -> float:
            self.optimizer.zero_grad(set_to_none=True)
            for degraded, clean in self._recent:
                d = degraded.to(self.device)
                c = clean.to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = self.model(d)
                loss = self.gt_criterion(pred.float(), c)
                (loss / self.accum_steps).backward()
            return grad_norm(self.model)

        try:
            # Like for like: the SAME (GT-only) loss in both precisions. The live
            # norm gn_amp is the full objective (KD terms included), so comparing
            # it to an fp32 GT-only norm mixed precision with objective.
            gn_bf16 = gt_grad_norm(True)
            gn_fp32 = gt_grad_norm(False)
        finally:
            for p, g in zip(trained, saved):
                p.grad = g
        self.log.warning(
            f"    PRECISION RECHECK (GT loss only): bf16 grad norm {gn_bf16:.6e}  vs  "
            f"fp32 grad norm {gn_fp32:.6e}  (ratio {gn_bf16 / max(gn_fp32, 1e-30):.3e}); "
            f"live full-objective bf16 norm {gn_amp:.6e}")
        return gn_fp32

    def _dump_spike(self, it: int, gn: float) -> None:
        """Save the micro-batches responsible for an anomalous gradient."""
        out = self.run_dir / "spikes"
        out.mkdir(exist_ok=True)
        path = out / f"step_{it}_gn_{gn:.3e}.pt"
        torch.save({"iteration": it, "grad_norm": gn,
                    "micro_batches": self._recent,
                    "model": {k: v.detach().cpu()
                              for k, v in self.model.state_dict().items()}},
                   path)
        stats = []
        for i, (d, c) in enumerate(self._recent):
            stats.append(
                f"    micro{i}: degraded[min {float(d.min()):.4f} "
                f"max {float(d.max()):.4f} mean {float(d.mean()):.4f}] "
                f"clean[min {float(c.min()):.4f} max {float(c.max()):.4f} "
                f"mean {float(c.mean()):.4f}] "
                f"nonfinite={int((~torch.isfinite(d)).sum()) + int((~torch.isfinite(c)).sum())}")
        self.log.warning(
            f"GRADIENT SPIKE at step {it}: norm {gn:.6e}\n"
            + "\n".join(stats)
            + f"\n    batch saved to {path}")
        if self.amp and self.device == "cuda":
            self._fp32_recheck(gn)

    def _note(self, name: str, value: float) -> float:
        """Record one micro-batch value of a loss term for the window average."""
        self._win.setdefault(name, []).append(value)
        return value

    def _adapter_params(self) -> list:
        """Parameters of the training-only KD adapters (never exported)."""
        params = []
        if self.adapter is not None:
            params += list(self.adapter.parameters())
        if self.enc_adapters is not None:
            params += list(self.enc_adapters.parameters())
        return params

    def save_checkpoint(self, path: Path) -> None:
        """Save everything needed for an exact resume."""
        rng = capture_rng_state()
        torch.save({
            "iteration": self.state.iteration,
            "best_psnr": self.state.best_psnr,
            "history": self.state.history,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict(),
            "rng_python": rng.python,
            "rng_numpy": rng.numpy,
            "rng_torch": rng.torch,
            "rng_cuda": rng.torch_cuda,
            "config": self.cfg,
            # only when encoder feature KD is on, so every other checkpoint is unchanged
            **({"enc_adapters": self.enc_adapters.state_dict()}
               if self.enc_adapters is not None else {}),
            # The bottleneck feature-KD adapter. Missing before 2026-10-06, so every
            # resume silently restarted it (reports/pipeline_review, finding 3).
            **({"adapter": self.adapter.state_dict()}
               if self.adapter is not None else {}),
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if self.enc_adapters is not None:
            if "enc_adapters" not in ck:
                raise ValueError(f"{path} has no enc_adapters but distill.enc_feat is on")
            self.enc_adapters.load_state_dict(ck["enc_adapters"])
        adapter_missing = self.adapter is not None and "adapter" not in ck
        if self.adapter is not None and not adapter_missing:
            self.adapter.load_state_dict(ck["adapter"])
        self.optimizer.load_state_dict(ck["optimizer"])
        if adapter_missing:
            # Checkpoint written before the adapter was saved: keep the freshly
            # initialised adapter, and drop ONLY its stale Adam moments so they
            # are not applied to weights they were never computed for.
            for p in self.adapter.parameters():
                self.optimizer.state.pop(p, None)
            self.log.warning(
                f"{path} has no saved bottleneck feature-KD adapter (written before "
                "2026-10-06); starting a fresh adapter and resetting its optimizer state")
        self.ema.load_state_dict(ck["ema"])
        self.state.iteration = ck["iteration"]
        self.state.best_psnr = ck["best_psnr"]
        self.state.history = ck.get("history", [])
        from src.utils.seeding import RNGState
        restore_rng_state(RNGState(ck["rng_python"], ck["rng_numpy"],
                                   ck["rng_torch"], ck["rng_cuda"]))
        self.data_offset = self._restore_data_position()
        self.log.info(f"resumed from {path} at iteration {self.state.iteration}")

    def _restore_data_position(self) -> int | None:
        """Point the batch sampler at the first micro-batch not yet trained on.

        Checkpoints are written on optimizer-step boundaries, and a skipped
        (non-finite) step still advances the iteration, so exactly
        ``iteration * accum_steps`` micro-batches have been consumed. Before
        2026-10-06 every resume restarted the stream at batch 0
        (reports/pipeline_review, finding 1). Returns the offset, or None when
        the loader's sampler cannot be positioned.
        """
        offset = self.state.iteration * self.accum_steps
        sampler = getattr(self.loader, "batch_sampler", None)
        if hasattr(sampler, "set_start_batch"):
            sampler.set_start_batch(offset)
            self.log.info(f"data stream resumes at micro-batch {offset}")
            return offset
        self.log.warning(
            "the training loader's sampler cannot be positioned; this resume "
            "restarts the data stream from its beginning")
        return None

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Evaluate EMA weights through the LOCKED harness.

        Returns an empty dict when neither ``val_tasks`` nor ``val_root`` was
        supplied. Note that validation always runs on the final iteration
        regardless of ``val_every``, so this path is reachable in any run
        configured without a validation set — it is warned about rather than
        allowed to raise deep inside the training loop.
        """
        if self.val_tasks is not None:
            return self._validate_multitask()
        if self.val_root is None:
            self.log.warning("no val_root configured — skipping validation")
            return {}
        backup = self.ema.copy_to(self.model)
        self.model.eval()
        try:
            results = {}
            if self.val_task != "denoise":
                # Paired tasks have no sigma axis: one pass over input/target.
                # Same locked harness and the same ADAIR_DEFAULT conventions --
                # only the dataset differs.
                ds = build_dataset(self.val_task, self.val_root)
                res = evaluate(self.model, iter(ds), name=self.val_task,
                               config=ADAIR_DEFAULT, device=self.device,
                               keep_per_image=False)
                return {"psnr": res.psnr, "ssim": res.ssim,
                        f"psnr_{self.val_task}": res.psnr,
                        f"ssim_{self.val_task}": res.ssim}
            for sigma in (15, 25, 50):
                ds = build_dataset("denoise", self.val_root, sigma=sigma,
                                   seed_mode="filename")
                res = evaluate(self.model, iter(ds), name=f"s{sigma}",
                               config=ADAIR_DEFAULT, device=self.device,
                               keep_per_image=False)
                results[f"psnr_s{sigma}"] = res.psnr
                results[f"ssim_s{sigma}"] = res.ssim
            results["psnr"] = sum(results[f"psnr_s{s}"] for s in (15, 25, 50)) / 3
            results["ssim"] = sum(results[f"ssim_s{s}"] for s in (15, 25, 50)) / 3
            return results
        finally:
            self.ema.restore(self.model, backup)
            self.model.train()

    @torch.no_grad()
    def _validate_multitask(self) -> dict[str, float]:
        """Evaluate EMA weights on ALL configured tasks, one held-out set per
        task (kd_feature_multitask — see reports/kd_feature_multitask/plan.md,
        section 4: the B0V2 eval gap). Before this, a mixed_task run's
        ``eval`` block never set ``val_task``, so ``validate()`` silently ran
        the single-task denoise branch above against BSD68 only — the
        completed B0V2 baseline (300k iters) has real denoise numbers and NO
        dehaze/derain numbers at all.

        ``psnr``/``ssim`` are the mean across tasks, so history.json keeps the
        same shape (one scalar `best_psnr` to track) as every single-task run;
        ``psnr_<task>``/``ssim_<task>`` carry the per-task breakdown that was
        previously missing.
        """
        backup = self.ema.copy_to(self.model)
        self.model.eval()
        try:
            results: dict[str, float] = {}
            per_task_psnr, per_task_ssim = [], []
            for task, root in self.val_tasks.items():
                if task == "denoise":
                    # Same 3-sigma sweep as the single-task branch, just
                    # against this task's own root instead of self.val_root.
                    sigma_psnr, sigma_ssim = [], []
                    for sigma in (15, 25, 50):
                        ds = build_dataset("denoise", root, sigma=sigma,
                                           seed_mode="filename")
                        res = evaluate(self.model, iter(ds), name=f"denoise_s{sigma}",
                                       config=ADAIR_DEFAULT, device=self.device,
                                       keep_per_image=False)
                        results[f"psnr_denoise_s{sigma}"] = res.psnr
                        results[f"ssim_denoise_s{sigma}"] = res.ssim
                        sigma_psnr.append(res.psnr)
                        sigma_ssim.append(res.ssim)
                    task_psnr = sum(sigma_psnr) / len(sigma_psnr)
                    task_ssim = sum(sigma_ssim) / len(sigma_ssim)
                else:
                    ds = build_dataset(task, root)
                    subset = self.val_lists.get(task)
                    noleak = (task == "derain" and self._rain_overlap
                              and Path(root).name.lower() == "rain100l")
                    res = evaluate(self.model, iter(ds), name=task,
                                   config=ADAIR_DEFAULT, device=self.device,
                                   keep_per_image=bool(subset or noleak))
                    task_psnr, task_ssim = res.psnr, res.ssim
                    if noleak:
                        # Rain100L GTs that are also BSD400 denoise-training images
                        # are inherited from the AdaIR protocol; report the rest too
                        # (decision 2026-10-06; pipeline review, finding 2).
                        rows = [r for r in res.per_image if r["name"] not in self._rain_overlap]
                        results["psnr_derain_noleak"] = sum(r["psnr"] for r in rows) / len(rows)
                        results["ssim_derain_noleak"] = sum(r["ssim"] for r in rows) / len(rows)
                results[f"psnr_{task}"] = task_psnr
                results[f"ssim_{task}"] = task_ssim
                if task != "denoise" and self.val_lists.get(task):
                    # Validation subset (e.g. clear-GT SOTS): its score drives the
                    # mean (and so best.pth); the full-set key above is unchanged.
                    rows = [r for r in res.per_image
                            if _in_name_list(r["name"], self.val_lists[task])]
                    if not rows:
                        raise ValueError(f"eval.val_lists[{task!r}] matches no image in {root}")
                    task_psnr = sum(r["psnr"] for r in rows) / len(rows)
                    task_ssim = sum(r["ssim"] for r in rows) / len(rows)
                    results[f"psnr_{task}_val"] = task_psnr
                    results[f"ssim_{task}_val"] = task_ssim
                per_task_psnr.append(task_psnr)
                per_task_ssim.append(task_ssim)
            results["psnr"] = sum(per_task_psnr) / len(per_task_psnr)
            results["ssim"] = sum(per_task_ssim) / len(per_task_ssim)
            return results
        finally:
            self.ema.restore(self.model, backup)
            self.model.train()

    def train(self) -> TrainState:
        """Run to ``total_iters``, validating and checkpointing periodically."""
        torch.cuda.reset_peak_memory_stats() if self.device == "cuda" else None
        self.model.train()
        scaler = torch.amp.GradScaler("cuda", enabled=False)  # bf16 needs no scaler
        it = self.state.iteration
        t0 = time.time()
        loss_accum, n_accum = 0.0, 0
        # Running max gradient norm since the last validation. Sampling gnorm
        # only at validation points cannot distinguish a single spike from
        # gradual drift — the exact question the Task 1.5b divergences turned
        # on. Tracking the max between logs removes that blind spot.
        max_gnorm = 0.0
        max_agnorm = 0.0           # same, for the training-only KD adapters
        clip_hits = 0
        # Optimizer steps dropped because the gradient was Inf/NaN. Counted and
        # logged rather than silently swallowed: a run that only survives by
        # skipping steps is not healthy, it is hiding.
        nonfinite_skips = 0
        # Anchors the clip-hit rate to the interval actually covered, which is
        # shorter than val_every on the first log after a resume.
        last_log_it = it

        # Gradient accumulation. `it` counts OPTIMIZER STEPS, not micro-batches,
        # so `total_iters` and the LR schedule mean the same thing whether or not
        # accumulation is active — which is what keeps a run at micro-batch 16 x
        # 2 comparable with one at native batch 32 (findings F8).
        micro = 0
        self.optimizer.zero_grad(set_to_none=True)

        while it < self.total_iters:
            # Third element is per-sample provenance -- a sigma from the
            # denoise loader, a {"task", "sigma"} dict from the multi-task one.
            # The loss uses neither; it is carried for diagnostics and for the
            # batch-composition assertions that F11 would have been caught by.
            #
            # use_cached_teacher: CachedTeacherDataset yields two EXTRA
            # tensors (the precomputed response/latent_pre -- see
            # reports/kd_feature_multitask/plan_cached_teacher.md) instead
            # of the live teacher ever running forward_with_latent() below.
            for batch in self.loader:
                if self.use_cached_teacher:
                    degraded, clean, cached_response, cached_latent, _provenance = batch
                else:
                    degraded, clean, _provenance = batch
                if it >= self.total_iters:
                    break
                lr = self._lr_at(it)
                for g in self.optimizer.param_groups:
                    g["lr"] = lr

                degraded = degraded.to(self.device, non_blocking=True)
                clean = clean.to(self.device, non_blocking=True)

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                    pred = self.model(degraded)
                    loss = self._gt_loss(pred.float(), clean, _provenance)
                    if self.mean_weight > 0:
                        # |mean(pred) - mean(clean)| per sample, averaged over
                        # the batch. Per-pixel this gradient is tiny but it is
                        # perfectly correlated across every pixel, so it acts
                        # only on the DC component -- the one term Charbonnier
                        # does not constrain.
                        _dm = (pred.float().mean(dim=(1, 2, 3))
                               - clean.float().mean(dim=(1, 2, 3))).abs().mean()
                        loss = loss + self.mean_weight * _dm
                        self._mean_last = float(_dm)
                    if self.aux_weight > 0:
                        # Purely a function of the STUDENT's own forward pass
                        # (`last_degradation_logits`, set as a side effect of
                        # `self.model(degraded)` above) — no teacher involved,
                        # so this runs regardless of whether a teacher is
                        # configured. Ground truth is `_provenance["task"]`,
                        # a per-sample LongTensor from the multi-task loader's
                        # default collation (see the loop comment below).
                        if self.model.last_degradation_logits is None:
                            raise RuntimeError(
                                "distill.aux_weight > 0 but "
                                "last_degradation_logits is None — the "
                                "model's DegradationHead never fired this "
                                "step")
                        task_ids = _provenance["task"].to(
                            self.device, non_blocking=True)
                        aux = F.cross_entropy(
                            self.model.last_degradation_logits.float(),
                            task_ids)
                        loss = loss + self.aux_weight * aux
                        self._aux_last = self._note("aux", float(aux))
                    if self.prog_weight > 0 and hasattr(self.model, "pop_stages"):
                        st = self.model.pop_stages()
                        if st and len(st) > 1:
                            if self._lf_blur is None:
                                _k, _s = 9, 3.0
                                _r = torch.arange(_k, device=self.device).float() - _k // 2
                                _g = torch.exp(-(_r ** 2) / (2 * _s ** 2))
                                self._lf_blur = (_g / _g.sum()).view(1, 1, 1, _k)
                            _w = self._lf_blur
                            _c = clean.shape[1]
                            def _blur(t, reps, _w=_w, _c=_c):
                                for _ in range(reps):
                                    t = F.conv2d(t, _w.expand(_c, 1, 1, _w.shape[-1]),
                                                 padding=(0, _w.shape[-1] // 2), groups=_c)
                                    t = F.conv2d(t, _w.transpose(2, 3).expand(
                                        _c, 1, _w.shape[-1], 1),
                                        padding=(_w.shape[-1] // 2, 0), groups=_c)
                                return t
                            pg = 0.0
                            # stage 0 gets the most blur, the last stage none: repeated
                            # application of the same kernel widens the low-pass, so the
                            # supervised band grows monotonically stage by stage.
                            for _i, _s_out in enumerate(st[:-1]):
                                reps = len(st) - 1 - _i
                                pg = pg + self.criterion(_blur(_s_out.float(), reps),
                                                         _blur(clean.float(), reps))
                            loss = loss + self.prog_weight * pg
                            self._prog_last = self._note("prog", float(pg))
                    if self.lf_weight > 0:
                        if self._lf_blur is None:
                            import math as _m
                            _k, _s = 9, 3.0
                            _r = torch.arange(_k, device=self.device).float() - _k // 2
                            _g = torch.exp(-(_r ** 2) / (2 * _s ** 2))
                            self._lf_blur = (_g / _g.sum()).view(1, 1, 1, _k)
                        _w = self._lf_blur
                        _c = pred.shape[1]
                        def _lp(t, _w=_w, _c=_c):
                            t = F.conv2d(t, _w.expand(_c, 1, 1, _w.shape[-1]),
                                         padding=(0, _w.shape[-1] // 2), groups=_c)
                            return F.conv2d(t, _w.transpose(2, 3).expand(_c, 1, _w.shape[-1], 1),
                                            padding=(_w.shape[-1] // 2, 0), groups=_c)
                        lf = self.criterion(_lp(pred.float()), _lp(clean.float()))
                        loss = loss + self.lf_weight * lf
                        self._lf_last = self._note("lf", float(lf))
                    if self.hf_spec_weight > 0:
                        # OUTSIDE autocast, in fp32: torch.fft has no bfloat16 kernel,
                        # the same constraint the teacher and distill.freq_weight obey.
                        from src.losses.frequency import weighted_spectrum_loss
                        with torch.autocast("cuda", enabled=False):
                            hs = weighted_spectrum_loss(
                                pred.float(), clean.float(),
                                weighting=self.hf_spec_weighting,
                                alpha=self.hf_spec_alpha, mode=self.hf_spec_mode)
                        loss = loss + self.hf_spec_weight * hs
                        self._hf_spec_last = self._note("hf_spec", float(hs))
                    if self.wav_weight > 0:
                        # fp32, restricted to the configured tasks' samples. A
                        # micro-batch with none of them adds an exact zero rather
                        # than skipping, so the graph never changes shape.
                        from src.losses.wavelet import wavelet_subband_loss
                        if isinstance(_provenance, dict):
                            _tid = _provenance["task"].to(self.device, non_blocking=True)
                            _sel = torch.zeros_like(_tid, dtype=torch.bool)
                            for _t in self.wav_task_ids:
                                _sel |= (_tid == _t)
                        else:            # single-task loader: every sample is that task
                            _sel = torch.ones(pred.shape[0], dtype=torch.bool,
                                              device=pred.device)
                        with torch.autocast("cuda", enabled=False):
                            if bool(_sel.any()):
                                wv = wavelet_subband_loss(
                                    pred.float()[_sel], clean.float()[_sel], self.wav_bands,
                                    degraded=degraded.float()[_sel],
                                    mask_thresh=self.wav_mask_thresh)
                            else:
                                wv = pred.float().sum() * 0.0
                        loss = loss + self.wav_weight * wv
                        self._wav_last = self._note("wav", float(wv))
                    if self.dfc_weight > 0:
                        # Supervise each DFMG gate's predicted band curve against
                        # the measured Degradation Frequency Curve of THIS batch.
                        # Without this the block's dfc_head is dead compute -- the
                        # gains train on PSNR alone, which is what the v1 arm did.
                        from src.models.decoder_freq_mining import (
                            DecoderFreqMiningGate, dfc_target)
                        preds = [m.pop_dfc() for m in self.model.modules()
                                 if isinstance(m, DecoderFreqMiningGate)]
                        preds = [p for p in preds if p is not None]
                        if preds:
                            with torch.autocast("cuda", enabled=False):
                                tgt = dfc_target(degraded.float(), clean.float(),
                                                 bands=preds[0].shape[1])
                                dfc = sum(F.smooth_l1_loss(p.float(), tgt)
                                          for p in preds) / len(preds)
                            loss = loss + self.dfc_weight * dfc
                            self._dfc_last = self._note("dfc", float(dfc))
                    if self.teacher is not None or self.use_cached_teacher:
                        # Response distillation: one extra term, matching the
                        # teacher's OUTPUT on the same input. No hooks, no
                        # adapters, no feature matching -- the student never
                        # learns to compute frequencies, only to reproduce what
                        # doing so produced (F7).
                        if self.use_cached_teacher:
                            # Precomputed by build_teacher_cache.py -- no live
                            # forward pass at all (the ~78% of a step's
                            # wall-clock time profile_step_cost.py measured
                            # for this, gone). Already fp32-equivalent
                            # (stored uint8/float16, upcast on read by
                            # CachedTeacherDataset) -- just move to device.
                            soft = cached_response.to(self.device, non_blocking=True)
                            teacher_latent = cached_latent.to(self.device, non_blocking=True) \
                                if self.adapter is not None else None
                        else:
                            # OUTSIDE autocast, in fp32. AdaIR's FreModule takes
                            # an FFT, and aten::fft_fft2 has no bfloat16 kernel
                            # -- the same frequency-domain machinery that makes
                            # the teacher undeployable (F7) also makes it
                            # unable to run in the student's training
                            # precision. The target is a fixed quantity
                            # anyway, so computing it at full precision costs
                            # only throughput.
                            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                                if self.adapter is not None:
                                    # Single teacher pass produces BOTH the
                                    # response target and latent_pre — no
                                    # second forward needed for the feature
                                    # term.
                                    soft, teacher_latent = self.teacher.forward_with_latent(
                                        degraded.float())
                                else:
                                    soft = self.teacher(degraded.float())
                            if self.task_teachers:
                                soft = self._route_teacher_targets(soft, degraded, _provenance)
                        # Task-selective KD: restrict the teacher's
                        # influence to the tasks named in distill.kd_tasks.
                        # Masking the SAMPLES (not scaling the loss) keeps the
                        # per-sample weight of a selected task identical to
                        # the unrestricted run, so the comparison isolates
                        # WHICH tasks get KD, not how strongly.
                        kd_mask = None
                        if self.kd_task_ids is not None:
                            _tids = _provenance["task"].to(
                                self.device, non_blocking=True)
                            kd_mask = torch.zeros_like(_tids, dtype=torch.bool)
                            for _t in self.kd_task_ids:
                                kd_mask |= (_tids == _t)
                        if kd_mask is not None and not bool(kd_mask.any()):
                            # No selected-task samples in this micro-batch.
                            # Multiply by zero rather than skipping, so the
                            # graph shape stays constant across steps.
                            kd = (pred.float().sum() * 0.0)
                        elif kd_mask is not None:
                            kd = self.criterion(pred.float()[kd_mask],
                                                soft.float()[kd_mask])
                        else:
                            kd = self.criterion(pred.float(), soft.float())
                        self._kd_scale_last = self._kd_scale(it)
                        loss = loss + self.kd_weight * self._kd_scale_last * kd
                        self._kd_last = float(kd)
                        if self.fold_path_weight > 0:
                            _wfp = self.fold_path_weight * max(0.0, 1.0 - it / self.fold_path_anneal)
                            if _wfp > 0:
                                from src.models.fold import fl_targets, per_path_losses
                                _m = self.model
                                with torch.autocast("cuda", enabled=False):
                                    _pp = {k: v.float() for k, v in _m.paths.items()}
                                    _jt = soft.float()
                                    if _jt.shape[-2:] != _pp["x"].shape[-2:]:
                                        raise ValueError("FOLD per-path targets need patch sizes that are "
                                                         f"multiples of 16, got {tuple(_jt.shape[-2:])}")
                                    _tg = fl_targets(_pp["x"], _jt, a_min=_m.a_min, a_max=_m.a_max)
                                    _lf, _ll = per_path_losses(_pp, _jt, _tg)
                                    _fp = _lf + _ll
                                loss = loss + _wfp * _fp
                                self._foldpath_last = self._note("foldpath", float(_fp))
                            else:
                                self._foldpath_last = self._note("foldpath", 0.0)
                        if self.freq_weight > 0:
                            # Also outside autocast: torch.fft has no bfloat16
                            # kernel, the same limitation as the teacher itself.
                            with torch.autocast("cuda", enabled=False):
                                fq = spectrum_loss(pred.float(), soft.float(),
                                                   mode=self.freq_mode)
                            loss = loss + self.freq_weight * fq
                            self._freq_last = float(fq)
                        if self.adapter is not None:
                            # Feature-level KD on the teacher's `latent_pre`
                            # bottleneck (kd_feature experiment, see
                            # reports/kd_feature/plan.md), not final-output
                            # pixels — TEST05.5 (teacher-experiments) found
                            # this representation, not the frequency pathway,
                            # is the well-supported distillation signal.
                            # `_student_middle_capture` was written by the
                            # forward hook during `self.model(degraded)`
                            # above, inside the SAME bfloat16 autocast region
                            # as `pred` — cast to float32 here to compare
                            # against the teacher's fp32 latent_pre, the same
                            # precision-matching pattern as the response and
                            # frequency terms.
                            if self._student_middle_capture is None:
                                raise RuntimeError(
                                    "feat_weight > 0 but the middle_blks hook "
                                    "never fired this step — the student "
                                    "forward pass did not call middle_blks")
                            with torch.autocast("cuda", enabled=False):
                                adapted = self.adapter.match_target(
                                    self._student_middle_capture.float(),
                                    teacher_latent.float())
                                _d = self._feat_distance(adapted, teacher_latent.float())
                                # Same sample mask as the response term --
                                # otherwise the feature term would keep
                                # distilling the tasks kd_tasks excluded.
                                if kd_mask is not None:
                                    feat = (_d[kd_mask].mean()
                                            if bool(kd_mask.any())
                                            else _d.sum() * 0.0)
                                else:
                                    feat = _d.mean()
                            loss = loss + self.feat_weight * self._kd_scale_last * feat
                            self._feat_last = self._note("feat", float(feat))
                            self._student_middle_capture = None
                        if self.enc_adapters is not None:
                            # Encoder/skip feature KD; hooks filled during this step's
                            # student and teacher forwards above.
                            ef = self._enc_feat_term(kd_mask)
                            loss = loss + self.enc_feat_weight * self._kd_scale_last * ef
                            self._encfeat_last = self._note("encfeat", float(ef))

                # Divide so accumulated gradients AVERAGE over the effective
                # batch rather than summing — otherwise the effective learning
                # rate scales with accum_steps.
                if self.spike_dump:
                    self._recent.append((degraded.detach().cpu(),
                                         clean.detach().cpu()))
                (loss / self.accum_steps).backward()
                loss_accum += float(loss.detach())
                n_accum += 1
                micro += 1

                if not torch.isfinite(loss):
                    self.log.error(
                        f"non-finite loss at optimizer step {it} "
                        f"(micro-batch {micro}) — diverged")
                    self.state.history.append(
                        {"iteration": it, "diverged": True,
                         "loss": float("nan"), "max_grad_norm": max_gnorm,
                         "clip_hits": clip_hits})
                    self._dump_history()
                    # tracker.finish() is NOT called here: metrics.json does not
                    # exist yet (train.py writes it after train() returns), so
                    # the artifact upload would miss it. train.py finishes the
                    # tracker on both the normal and diverged path, once, after
                    # write_metrics.
                    return self.state

                if micro < self.accum_steps:
                    continue                      # keep accumulating

                # --- one optimizer step, on the full effective batch ---
                gn = grad_norm(self.model)
                max_gnorm = max(max_gnorm, gn)
                # Training-only KD adapters: checked and clipped SEPARATELY, so the
                # student's own norm, clip and logged gnorm are exactly as before
                # (decision 2026-10-06; reports/pipeline_review, finding 5).
                adapter_params = self._adapter_params()
                agn = params_grad_norm(adapter_params) if adapter_params else 0.0
                max_agnorm = max(max_agnorm, agn)
                if self.trace_every and it % self.trace_every == 0:
                    self._trace(it, lr, float(loss.detach()), gn)
                if self.spike_dump and gn > self.spike_dump:
                    self._dump_spike(it, gn)
                self._recent = []

                # Non-finite gradients must never reach the weights. Clipping is
                # NOT a guard against them: clip_grad_norm_ computes
                # clip_coef = max_norm / (total_norm + eps), which for an Inf
                # norm is ~0, and inf * 0 = nan — so clipping actively CONVERTS
                # an Inf gradient into NaN weights. Skip the step instead; the
                # gradients are zeroed below, so the batch is simply dropped.
                # Falls through to the normal iteration accounting below rather
                # than `continue`-ing: a skipped step is still a step, and must
                # still validate, log and checkpoint. Otherwise a run in which
                # every step is skipped would produce no diagnostics at all —
                # exactly when they are most needed.
                if not (math.isfinite(gn) and math.isfinite(agn)):
                    nonfinite_skips += 1
                    self.log.warning(
                        f"non-finite gradient norm (student {gn}, adapters {agn}) at "
                        f"optimizer step {it}; skipping step (total skipped: {nonfinite_skips})")
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    if self.grad_clip:
                        if gn > self.grad_clip:
                            clip_hits += 1
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                       self.grad_clip)
                        if adapter_params:
                            torch.nn.utils.clip_grad_norm_(adapter_params,
                                                           self.grad_clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.ema.update(self.model)
                micro = 0

                it += 1
                self.state.iteration = it

                if it % self.val_every == 0 or it == self.total_iters:
                    # Read (and reset) clamp counters BEFORE any diagnostic or
                    # validation forward pass. activation_stats runs one forward
                    # and validate() runs one per BSD68 image, at full
                    # resolution rather than 128px crops — counting those would
                    # measure engagement on a different input distribution than
                    # the one training actually sees, which is the whole point
                    # of the metric.
                    clamp_stats = self._clamp_stats()
                    acts = activation_stats(self.model, degraded[:1])
                    metrics = self.validate()
                    if not metrics:
                        metrics = {"psnr": float("nan"), "ssim": float("nan")}
                    peak = (torch.cuda.max_memory_allocated() / 2**30
                            if self.device == "cuda" else 0.0)
                    # Both counters cover only the interval since the last log
                    # (they are reset below), so the rate is per-interval.
                    steps_since = it - last_log_it
                    row = {
                        "iteration": it,
                        "lr": lr,
                        "loss": loss_accum / max(1, n_accum),
                        "grad_norm": gn,
                        "max_grad_norm": max_gnorm,
                        **({"adapter_max_grad_norm": max_agnorm}
                           if self._adapter_params() else {}),
                        "clip_hits": clip_hits,
                        "clip_rate": clip_hits / max(1, steps_since),
                        "nonfinite_skips": nonfinite_skips,
                        **clamp_stats,
                        "peak_vram_gb": peak,
                        "elapsed_s": time.time() - t0,
                        **metrics,
                        **{f"act_{k}": v for k, v in acts.items()},
                        # Raw (unweighted) feature-KD term — logged so its
                        # scale relative to the pixel/response terms can
                        # actually be checked, rather than only seeing the
                        # combined `loss` and guessing which term dominates.
                        **({"feat_last": self._feat_last} if self.feat_weight > 0 else {}),
                        **({"encfeat_last": self._encfeat_last}
                           if self.enc_adapters is not None else {}),
                        # Raw (unweighted) auxiliary degradation-classification
                        # CE — logged so it can be checked to actually decrease
                        # (a stuck value would mean the head/FiLM aren't
                        # learning despite the smoke test showing gradient
                        # flow in isolation).
                        **({"aux_last": self._aux_last} if self.aux_weight > 0 else {}),
                        **({"dfc_last": self._dfc_last} if self.dfc_weight > 0 else {}),
                        **({"lf_last": self._lf_last} if self.lf_weight > 0 else {}),
                        **({"hf_spec_last": self._hf_spec_last} if self.hf_spec_weight > 0 else {}),
                        **({"wav_last": self._wav_last} if self.wav_weight > 0 else {}),
                        **({"foldpath_last": self._foldpath_last} if self.fold_path_weight > 0 else {}),
                        **({"kd_scale": self._kd_scale_last} if self.kd_schedule else {}),
                        **{f"route_gap_{self._task_names[t]}": g
                           for t, g in self._route_gap_last.items()},
                        **({"prog_last": self._prog_last} if self.prog_weight > 0 else {}),
                        **{f"{k}_avg": sum(v) / len(v) for k, v in self._win.items() if v},
                    }
                    self.state.history.append(row)
                    self.tracker.log_metrics(row, step=it)
                    self.log.info(
                        f"it {it:6d}  loss {row['loss']:.5f}  psnr {metrics['psnr']:.3f}  "
                        f"ssim {metrics['ssim']:.4f}  gnorm {gn:.3f}  "
                        f"maxgn {max_gnorm:.3f}  "
                        + (f"feat {row['feat_last']:.5f}  " if "feat_last" in row else "")
                        + (f"encfeat {row['encfeat_last']:.5f}  " if "encfeat_last" in row else "")
                        + (f"aux {row['aux_last']:.5f}  " if "aux_last" in row else "")
                        + (f"hfspec {row['hf_spec_last']:.5f}  " if "hf_spec_last" in row else "")
                        + (f"wav {row['wav_last']:.5f}  " if "wav_last" in row else "")
                        + (f"foldpath {row['foldpath_last']:.5f}  " if "foldpath_last" in row else "")
                        + f"clip {clip_hits}/{steps_since} ({row['clip_rate']:.1%})  "
                        f"skip {nonfinite_skips}  "
                        + (f"clampeng {row['clamp_engage_rate']:.2%} "
                           f"premax {row['clamp_max_preclamp']:.4g}  "
                           if "clamp_engage_rate" in row else "")
                        # Deep-stage clamp printed only when it EXISTS, and
                        # its engagement is the F12 watch item: it is
                        # expected to stay at 0.00%, so a non-zero value
                        # here is the signal, not noise.
                        + (f"deepeng {row['deep_clamp_engage_rate']:.2%} "
                           f"deeppremax {row['deep_clamp_max_preclamp']:.4g}  "
                           if "deep_clamp_engage_rate" in row else "")
                        + f"vram {peak:.2f}GB")
                    loss_accum, n_accum = 0.0, 0
                    max_gnorm, clip_hits = 0.0, 0
                    max_agnorm = 0.0
                    self._win = {}
                    nonfinite_skips = 0
                    last_log_it = it
                    self._dump_history()

                    if metrics["psnr"] > self.state.best_psnr:
                        self.state.best_psnr = metrics["psnr"]
                        self.save_checkpoint(self.run_dir / "best.pth")

                if it % self.ckpt_every == 0:
                    self.save_checkpoint(self.run_dir / "last.pth")

        self.save_checkpoint(self.run_dir / "last.pth")
        self._dump_history()
        return self.state

    def _dump_history(self) -> None:
        (self.run_dir / "history.json").write_text(
            json.dumps(self.state.history, indent=2), encoding="utf-8")
