"""The archive never replaces an archived student with different bytes."""
from pathlib import Path

from scripts.adair_audit import archive_students as arch


def test_place_copies_skips_identical_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(arch, "DEST", tmp_path / "dest")
    arch.DEST.mkdir()
    run_a, run_b = tmp_path / "S39_seed0_A", tmp_path / "S39_seed0_B"
    for run, payload in ((run_a, b"weights A"), (run_b, b"weights B")):
        run.mkdir()
        (run / "last.pth").write_bytes(payload)

    assert arch._place(run_a / "last.pth", "student.pt", run_a) == "student.pt"
    # re-archiving the same run (a manifest refresh) copies nothing
    assert arch._place(run_a / "last.pth", "student.pt", run_a) == "student.pt"
    assert sorted(p.name for p in arch.DEST.iterdir()) == ["student.pt"]
    # a different run goes in beside it; the first file is untouched
    alt = arch._place(run_b / "last.pth", "student.pt", run_b)
    assert alt == "student__S39_seed0_B.pt"
    assert (arch.DEST / "student.pt").read_bytes() == b"weights A"
    assert (arch.DEST / alt).read_bytes() == b"weights B"


def test_every_queue_arm_has_an_archive_name():
    from scripts.adair_audit.run_queue import CATCH_UP, EXTERNAL, ORDER
    for arm, name in ORDER + CATCH_UP:
        assert arm in arch.PLAN, arm
        assert arch.AUDIT_NAME[arm] == name, (arm, arch.AUDIT_NAME[arm], name)
    for arm in EXTERNAL:                           # archived from the checkout it trained in
        assert arm in arch.PLAN and arm in arch.RUN_ROOTS and arch.ARM_TOTAL_ITERS[arm] == 90000
