"""run_queue's launch decisions: what counts as a job on the card, and NPU follow-up.

Everything here runs on synthetic process tables and a fake AI Hub state; nothing is
signalled, launched or submitted.
"""
import json
import os

import pytest

from scripts.adair_audit import run_queue as rq

PY = "/env/bin/python"


def _train(arm, *extra):
    return [PY, "-m", "src.train.train", "--arm", arm, "--seed", "0", *extra]


def test_dataloader_workers_are_not_counted_as_jobs():
    # S34 was observed as 7 processes with one argv: the main process + 6 workers.
    table = {100: (1, _train("S34-PAFB-V2"))}
    table.update({101 + i: (100, _train("S34-PAFB-V2")) for i in range(6)})
    table[200] = (1, _train("S36-ENERGY-PAFB"))
    table[201] = (200, _train("S36-ENERGY-PAFB"))
    assert [(p["pid"], p["arm"]) for p in rq.select_training(table)] == [
        (100, "S34-PAFB-V2"), (200, "S36-ENERGY-PAFB")]


def test_a_run_launched_through_a_shell_still_counts_once():
    # Codex starts runs as `bash -lc "... python -m src.train.train ..."`: the shell's
    # argv is one string, so it is not a candidate and the python child is the main.
    table = {50: (1, ["/bin/bash", "-lc", "python -m src.train.train --arm S36-ENERGY-PAFB"]),
             51: (50, _train("S36-ENERGY-PAFB")),
             52: (51, _train("S36-ENERGY-PAFB"))}
    assert [p["pid"] for p in rq.select_training(table)] == [51]


def test_smoke_runs_and_excluded_pids_hold_no_slot():
    table = {10: (1, _train("S39-FOCALFREQ", "--smoke", "2")),
             11: (10, _train("S39-FOCALFREQ", "--smoke", "2")),
             20: (1, _train("S41-KD-DEHAZESPEC"))}
    assert rq.select_training(table) == [{"pid": 20, "arm": "S41-KD-DEHAZESPEC"}]
    assert rq.select_training(table, exclude={20}) == []


def test_foreign_gpu_jobs_take_a_slot_but_training_and_own_children_do_not():
    table = {100: (1, _train("S34-PAFB-V2")),
             400: (399, [PY, "/home/x/Himeth/AdaIR/finetune/finetune_teacher_real.py", "--iters", "8000"]),
             399: (1, ["bash", "AdaIR/finetune/run_hazenoise.sh"]),
             900: (1, [PY, "-m", "scripts.adair_audit.run_queue"]),
             901: (900, [PY, "-m", "scripts.adair_audit.student", "s39_focalfreq", "--evaluate"])}
    training = rq.select_training(table)
    foreign = rq.foreign_gpu_jobs(table, {100, 400, 901}, training, runner=900)
    assert [f["pid"] for f in foreign] == [400]
    assert "finetune_teacher_real.py" in foreign[0]["cmd"]


def test_chain_reserves_the_slot_between_s34_and_s35():
    chain = {7: (1, ["bash", "scripts/adair_audit/chain_s34_s35.sh"])}
    s34 = [{"pid": 100, "arm": "S34-PAFB-V2"}]
    s35 = [{"pid": 101, "arm": "S35-KD-FREQTEACHER"}]
    assert rq.chain_pending(chain, []) is True          # S34 exited, S35 not started yet
    assert rq.chain_pending(chain, s34) is False        # S34 still holds the slot itself
    assert rq.chain_pending(chain, s35) is False        # S35 holds it
    assert rq.chain_pending({}, []) is False            # no chain, nothing reserved


def test_card_adds_training_foreign_and_reserved(monkeypatch):
    table = {100: (1, _train("S35-KD-FREQTEACHER")),
             400: (1, [PY, "finetune_teacher_real.py"])}
    monkeypatch.setattr(rq, "proc_table", lambda: table)
    monkeypatch.setattr(rq, "gpu_pids", lambda: {100, 400})
    monkeypatch.setattr(rq, "free_vram_mib", lambda: 11084)          # measured 2026-09-23 21:59
    c = rq.card()
    assert (c["ours"], c["used"], c["reserved"]) == (1, 2, False)
    big = rq.need_mib("S39-FOCALFREQ") + rq.HEADROOM_MIB
    assert rq._fits(c, big, need_slot=True)                  # a batch-16 arm fits beside them
    assert "S35-KD-FREQTEACHER" in rq.describe(c) and "finetune_teacher_real.py" in rq.describe(c)
    assert not rq._fits({**c, "free": 8800}, big, need_slot=True)                        # VRAM gate
    assert rq._fits({**c, "free": 8800}, rq.EVAL_MIB + rq.HEADROOM_MIB, need_slot=False)  # evals: memory only


def test_backstop_caps_on_project_runs_and_on_the_whole_card():
    base = {"free": 30000, "training": [], "foreign": [], "reserved": False}
    need = rq.need_mib("S39-FOCALFREQ")
    assert not rq._fits({**base, "ours": rq.MAX_TRAINING, "used": rq.MAX_TRAINING}, need, need_slot=True)
    assert not rq._fits({**base, "ours": 1, "used": rq.MAX_ON_CARD}, need, need_slot=True)
    assert rq._fits({**base, "ours": 1, "used": 2}, need, need_slot=True)
    assert rq._fits({**base, "ours": 9, "used": 9}, rq.EVAL_MIB, need_slot=False)      # evals ignore slots


def test_need_comes_from_the_arm_batch_size():
    assert rq.need_mib("S40-KD-TEACHERCTRL") == rq.NEED_BY_BATCH[8]      # batch 8 x accum 4, like S35
    for arm in ("S39-FOCALFREQ", "S41-KD-DEHAZESPEC", "S42-MDTA-DEC1", "S43-CONT-BASE"):
        assert rq.need_mib(arm) == rq.NEED_BY_BATCH[16], arm
    assert rq.need_mib("S36-ENERGY-PAFB") == rq.EXTERNAL["S36-ENERGY-PAFB"]["need_mib"]


def test_first_fit_lets_a_small_arm_past_a_big_one(monkeypatch):
    monkeypatch.setattr(rq, "run_state", lambda arm: ("absent", None))
    teammate = [{"pid": 400, "cmd": "finetune_teacher_real.py"}]
    c = {"free": 7000, "ours": 1, "used": 2, "training": [], "foreign": teammate, "reserved": False}
    assert rq.pick_launch(["S39-FOCALFREQ", "S40-KD-TEACHERCTRL"], c) == "S40-KD-TEACHERCTRL"
    assert rq.pick_launch(["S39-FOCALFREQ"], c) is None
    monkeypatch.setattr(rq, "run_state", lambda arm: ("running", None))     # running elsewhere
    assert rq.pick_launch(["S40-KD-TEACHERCTRL"], {**c, "free": 20000}) is None


def test_a_teammate_job_ending_starts_a_grace_period():
    seen, hold, gone = rq.update_grace({11, 22}, {22}, 0.0, 1000.0)
    assert gone == {11} and hold == 1000.0 + rq.GRACE_S and seen == {22}
    seen, hold, gone = rq.update_grace(seen, {22, 33}, hold, 1100.0)       # a new job is not a gap
    assert gone == set() and hold == 1000.0 + rq.GRACE_S


def _external(monkeypatch, tmp_path):
    root = tmp_path / "s36-energy"
    run = root / "runs" / "1p5b" / "S36-ENERGY-PAFB" / "S36-ENERGY-PAFB_seed0_20260923_091339"
    run.mkdir(parents=True)
    (run / "last.pth").write_bytes(b"x")
    spec = {**rq.EXTERNAL["S36-ENERGY-PAFB"], "root": root}
    monkeypatch.setattr(rq, "EXTERNAL", {"S36-ENERGY-PAFB": spec})
    monkeypatch.setattr(rq, "training_processes", lambda: [])
    return root, run


def test_external_run_state_reads_its_own_checkout(tmp_path, monkeypatch):
    _, run = _external(monkeypatch, tmp_path)
    assert rq.run_state("S36-ENERGY-PAFB") == ("resumable", run)
    (run / "metrics.json").write_text(json.dumps({"iterations": 90000}))
    assert rq.run_state("S36-ENERGY-PAFB") == ("complete", run)


def test_external_arm_is_resumed_in_its_checkout_and_never_started_fresh(tmp_path, monkeypatch):
    root, run = _external(monkeypatch, tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/export/only/deps")
    seen = {}
    monkeypatch.setattr(rq.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, **kw) or "proc")
    assert rq.launch("S36-ENERGY-PAFB", "resumable", run) == "proc"
    assert seen["cwd"] == root
    assert seen["cmd"][seen["cmd"].index("--resume") + 1] == str(run / "last.pth")
    assert seen["env"]["ADAIR_WEIGHTS"].endswith("weights_stable/models")
    assert "PYTHONPATH" not in seen["env"]          # training runs in the controls' environment
    with pytest.raises(RuntimeError):
        rq.launch("S36-ENERGY-PAFB", "absent", None)


def test_ppid_reads_the_real_proc_entry():
    assert rq._ppid(os.getpid()) == os.getppid()


def test_collect_npu_polls_only_open_rows_and_refreshes_the_archive(tmp_path, monkeypatch):
    from scripts.adair_audit import hub
    state = tmp_path / "hub_jobs.json"
    state.write_text(json.dumps({
        "student_s39_focalfreq": {"status": "compile_pending", "compile": "j1"},
        "student_s34_pafb_v2": {"status": "profiled", "placement": {}},     # terminal
        "someone_elses_job": {"status": "compile_pending", "compile": "j9"},
    }))
    monkeypatch.setattr(hub, "STATE", state)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "collect" in cmd:                       # the collect finishes the open job
            rows = json.loads(state.read_text())
            rows["student_s39_focalfreq"]["status"] = "profiled"
            state.write_text(json.dumps(rows))

    monkeypatch.setattr(rq.subprocess, "run", fake_run)
    still = rq.collect_npu({"S39-FOCALFREQ": "s39_focalfreq", "S34-PAFB-V2": "s34_pafb_v2"})
    assert still == 0
    collect = [c for c in calls if "collect" in c]
    assert len(collect) == 1 and collect[0][-2:] == ["--name", "student_s39_focalfreq"]
    archive = [c for c in calls if "scripts.adair_audit.archive_students" in c]
    assert archive == [[rq.PY, "-m", "scripts.adair_audit.archive_students", "--arms", "S39-FOCALFREQ"]]


def test_collect_npu_is_a_no_op_without_open_rows(tmp_path, monkeypatch):
    from scripts.adair_audit import hub
    monkeypatch.setattr(hub, "STATE", tmp_path / "missing.json")
    monkeypatch.setattr(rq.subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    assert rq.collect_npu({"S39-FOCALFREQ": "s39_focalfreq"}) == 0


def test_team_reserve_holds_while_no_teammate_job_runs(monkeypatch):
    # 2026-09-23: our jobs filled the card while a teammate's waiter needed 10 GB free.
    monkeypatch.setattr(rq, "run_state", lambda arm: ("absent", None))
    empty = {"free": 24072, "ours": 0, "used": 0, "training": [], "foreign": [], "reserved": False}
    assert rq.launch_need("S40-KD-TEACHERCTRL", empty) == rq.NEED_BY_BATCH[8] + rq.TEAM_RESERVE_MIB
    assert rq.pick_launch(["S39-FOCALFREQ"], empty) == "S39-FOCALFREQ"            # 24 GB: fits
    after_two = {**empty, "free": 24072 - 3904 - 7700, "ours": 2, "used": 2}
    # two of ours already on the card: the 2-run cap stops a third, so ~10 GB stays free
    # even though the lowered TEAM_RESERVE_MIB alone would let a batch-8 job fit
    assert rq.pick_launch(["S40-KD-TEACHERCTRL"], after_two) is None
    busy = {**after_two, "foreign": [{"pid": 7, "cmd": "x"}], "used": 3}          # teammate running:
    assert rq.launch_need("S40-KD-TEACHERCTRL", busy) == rq.NEED_BY_BATCH[8] + rq.HEADROOM_MIB
