"""S39-S46 must each be ONE change from a named control.

A config that silently drifts in a second key (S35's batch 8x accum 4, for one)
turns a one-variable comparison into two confounded ones. The generator checked
this once; this keeps it checked.
"""
import pytest
import yaml

from src.train.train import ARMS
from src.utils.config import REPO_ROOT


def _flat(d, p=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{p}.{k}" if p else str(k)
        if isinstance(v, dict) and v:
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def _cfg(arm):
    return _flat(yaml.safe_load((REPO_ROOT / ARMS[arm]["config"]).read_text()))


CONT = {"optim.lr", "schedule.total_iters", "schedule.warmup_iters",
        "train.init_from", "train.init_weights"}
CASES = [
    ("S39-FOCALFREQ", "S11-W24-KD",
     {"loss.hf_spec_weight", "loss.hf_spec_weighting", "loss.hf_spec_alpha", "loss.hf_spec_mode"}),
    ("S40-KD-TEACHERCTRL", "S35-KD-FREQTEACHER", {"distill.teacher_task"}),
    ("S41-KD-DEHAZESPEC", "S11-W24-KD", {"distill.teacher_by_task.dehaze"}),
    ("S42-MDTA-DEC1", "S11-W24-KD", {"arch.mdta_stages"}),
    ("S43-CONT-BASE", "S11-W24-KD", CONT),
    ("S44-CONT-MSE", "S43-CONT-BASE", {"loss.gt_name"}),
    ("S45-CONT-KDDECAY", "S43-CONT-BASE",
     {"distill.weight_schedule.kind", "distill.weight_schedule.to"}),
    ("S46-CONT-MSE-KDDECAY", "S43-CONT-BASE",
     {"loss.gt_name", "distill.weight_schedule.kind", "distill.weight_schedule.to"}),
    # + two diagnostics-only keys (spike dump, per-step trace): they log, never update
    ("S47-WAVSUB", "S11-W24-KD",
     {"loss.wav_weight", "loss.wav_bands", "loss.wav_tasks", "loss.wav_mask_thresh",
      "train.spike_dump_threshold", "train.trace_every"}),
    ("S48-ENCKD", "S47-WAVSUB",
     {"distill.enc_feat.weight", "distill.enc_feat.loss", "distill.enc_feat.pairs"}),
    ("S50-TASKCOND", "S48-ENCKD", {"arch.task_cond", "distill.aux_weight", "train.amp"}),
    ("S51-GSCA", "S48-ENCKD", {"arch.global_dec_sca"}),
    ("S11-W24-KD-ELGIN", "S11-W24-KD", {"train.amp"}),
    ("S47-WAVSUB-ELGIN", "S11-W24-KD-ELGIN",
     {"loss.wav_weight", "loss.wav_bands", "loss.wav_tasks", "loss.wav_mask_thresh",
      "train.spike_dump_threshold", "train.trace_every"}),
]


@pytest.mark.parametrize("arm,control,expect", CASES, ids=[c[0] for c in CASES])
def test_yaml_differs_from_its_control_only_in_the_intended_keys(arm, control, expect):
    a, b = _cfg(control), _cfg(arm)
    changed = {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}
    assert changed == expect, f"{arm} vs {control}: {sorted(changed)}"


@pytest.mark.parametrize("arm,control,expect", CASES, ids=[c[0] for c in CASES])
def test_registry_norm_matches_the_control_plus_arch_changes(arm, control, expect):
    arch_changes = {k.split(".", 1)[1] for k in expect if k.startswith("arch.")}
    base, mine = ARMS[control]["norm"], ARMS[arm]["norm"]
    extra = set(mine) - set(base)
    assert extra == arch_changes, f"{arm}: unexpected norm keys {sorted(extra)}"
    for k, v in base.items():
        assert mine.get(k) == v, f"{arm}: norm[{k!r}] differs from {control}"


@pytest.mark.parametrize("arm", [c[0] for c in CASES])
def test_registry_norm_agrees_with_the_yaml_arch(arm):
    """The registry and the YAML must describe the same network."""
    cfg = yaml.safe_load((REPO_ROOT / ARMS[arm]["config"]).read_text())
    for k, v in ARMS[arm]["norm"].items():
        if k in cfg.get("arch", {}):
            assert cfg["arch"][k] == v, f"{arm}: arch.{k} YAML {cfg['arch'][k]!r} != registry {v!r}"


def test_continuations_carry_no_machine_absolute_path():
    for arm in ("S43-CONT-BASE", "S44-CONT-MSE", "S45-CONT-KDDECAY", "S46-CONT-MSE-KDDECAY"):
        assert not _cfg(arm)["train.init_from"].startswith("/"), arm
