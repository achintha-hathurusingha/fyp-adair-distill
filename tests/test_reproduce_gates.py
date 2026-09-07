"""The reproduction gates must be RUNNABLE, on leak-free sets, with real weights.

WHY THIS EXISTS. Two of the three reproduction gates in ``src.eval.reproduce``
had never executed once, and ``src.eval.specialist_gap`` had never executed at
all. Nothing failed loudly, because every fault was in a path string that only
resolves at run time:

  * ``test/derain/Rain100L`` -- the directory is ``rain100L``. Case-insensitive
    on the Windows side where it was written, fatal on Linux.
  * ``test/dehaze`` -- not an evaluable root; ``test/dehaze/sots_clean`` is.
  * ``data/ckpt/inference/adair3d.pth`` as the default checkpoint -- that
    directory does not exist on any machine. The released weights are
    ``.ckpt`` under ``adair_weights_root``.
  * ``SPECIALISTS`` naming ``adair-single-*.pth`` -- the files on disk are
    ``.ckpt``, so every specialist silently hit the "not found" SKIP branch and
    the script exited with "no tasks evaluated".

A gate that cannot run is worse than no gate: it reads as a passing check. So
these tests construct every task and resolve every checkpoint, which is exactly
the work that was silently broken, without needing a GPU or a forward pass.

The leak check is the load-bearing one. ``test/derain/demo`` and
``test/dehaze/demo`` are carved from training data and inflate derain by
+1.08 dB and dehaze by +4.57 dB; wiring a gate to either would manufacture a
pass. Only ``bsd68`` / ``rain100L`` / ``sots_clean`` are leak-free.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.eval.reproduce import PUBLISHED, build_tasks
from src.eval.specialist_gap import SPECIALIST_FAMILIES, resolve_checkpoint
from src.utils.config import REPO_ROOT, load_paths, teacher_checkpoint

#: Image counts on the leak-free sets, verified on devon 2026-09-07.
#: dehaze carries 424 inputs over 417 targets -- several hazy variants share one
#: clear target via AdaIR's ``name.split('_')[0]`` rule. That is the dataset's
#: design, NOT a pairing bug to "fix".
EXPECTED_PAIRS = {
    "denoise_bsd68_s15": 68,
    "denoise_bsd68_s25": 68,
    "denoise_bsd68_s50": 68,
    "derain_rain100l": 100,
    "dehaze_sots": 424,
}


def _data_root() -> Path:
    root = Path(load_paths()["data_root"])
    return root if root.is_absolute() else REPO_ROOT / root


@pytest.fixture(scope="module")
def tasks():
    """Every gate task, constructed. Construction itself resolves each pair."""
    root = _data_root()
    if not root.exists():
        pytest.skip(f"data_root {root} not present on this machine")
    return build_tasks(root, "filename")


def _paths_of(dataset) -> list[Path]:
    """Every filesystem path a task dataset will read."""
    if hasattr(dataset, "pairs"):
        return [p for pair in dataset.pairs for p in pair]
    return list(dataset.files)


def test_every_published_task_is_constructible(tasks):
    """Each task named in PUBLISHED must actually build -- no missing roots."""
    missing = sorted(set(PUBLISHED) - set(tasks))
    assert not missing, f"PUBLISHED names no buildable task: {missing}"


def test_task_counts_match_the_leak_free_sets(tasks):
    """Guards the root paths: a wrong root shows up as a wrong image count."""
    actual = {name: len(ds) for name, ds in tasks.items()}
    assert actual == EXPECTED_PAIRS


def test_no_task_reads_a_leaked_directory(tasks):
    """No gate may touch test/*/demo -- those are carved from training data."""
    for name, dataset in tasks.items():
        for path in _paths_of(dataset):
            parts = path.parts
            assert "demo" not in parts, (
                f"{name} reads leaked path {path}; only bsd68 / rain100L / "
                "sots_clean are leak-free")


def test_every_pair_target_exists(tasks):
    """Pairing is resolved up front, so a broken rule must fail here, loudly."""
    for name, dataset in tasks.items():
        for path in _paths_of(dataset):
            assert path.exists(), f"{name}: missing {path}"


def test_dehaze_targets_are_many_to_one(tasks):
    """424 inputs over 417 distinct targets -- documented, expected, not a bug."""
    pairs = tasks["dehaze_sots"].pairs
    assert len(pairs) == 424
    assert len({tgt for _, tgt in pairs}) == 417


def test_teacher_checkpoints_resolve_and_exist():
    """The canonical resolver must find real files -- not ``.pth`` phantoms."""
    for task in ("all_in_one", *SPECIALIST_FAMILIES):
        path = teacher_checkpoint(task)
        assert path.is_absolute() and path.exists(), f"{task}: {path}"


def test_specialist_gap_resolves_every_family_by_default():
    """With no --ckpt-dir / --all-in-one, every model must resolve to a file."""
    for task in ("all_in_one", *SPECIALIST_FAMILIES):
        assert resolve_checkpoint(task, None, None).exists()


def test_eval_cli_hardcodes_no_checkpoint_path():
    """The dead ``data/ckpt/inference`` default must not come back."""
    for rel in ("src/eval/reproduce.py", "src/eval/specialist_gap.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "data/ckpt" not in text, (
            f"{rel} hardcodes a checkpoint path again; resolve through "
            "src.utils.config.teacher_checkpoint instead")
