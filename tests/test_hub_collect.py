"""hub.collect against a fake AI Hub: which rows it polls, and error isolation.

The real client is replaced wholesale, so nothing is contacted or submitted -- a
submit call in any of these paths fails the test.
"""
import json
from types import SimpleNamespace

import pytest

from scripts.adair_audit import hub as hub_mod


class FakeHub:
    def __init__(self, statuses, broken=()):
        self.statuses, self.broken, self.polled = statuses, set(broken), []

    def get_job(self, job_id):
        self.polled.append(job_id)
        if job_id in self.broken:
            raise ConnectionError("hub unreachable")
        finished, success = self.statuses[job_id]
        return SimpleNamespace(get_status=lambda: SimpleNamespace(finished=finished, success=success))

    def submit_profile_job(self, **kw):
        pytest.fail("collect must not submit a profile job for these rows")

    def submit_inference_job(self, **kw):
        pytest.fail("collect must not submit an inference job for these rows")


ROWS = {
    "done": {"status": "profiled", "compile": "c-done"},
    "done_parity": {"status": "profiled", "compile": "c-dp", "inference": "i-dp",
                    "numerics": {"relative_l2": 0.01}},
    "failed": {"status": "compile_failed", "compile": "c-failed"},
    "pending": {"status": "compile_pending", "compile": "c-pending"},
    "other": {"status": "compile_pending", "compile": "c-other"},
}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    state = tmp_path / "hub_jobs.json"
    state.write_text(json.dumps(ROWS))
    monkeypatch.setattr(hub_mod, "STATE", state)
    monkeypatch.setattr(hub_mod, "OUT", tmp_path)
    fake = FakeHub({"c-pending": (False, False), "c-other": (False, False)}, broken={"c-other"})
    monkeypatch.setattr(hub_mod, "hub", fake)
    return fake, state


def test_finished_rows_are_never_polled(fake):
    fake_hub, state = fake
    hub_mod.collect(["pending"])
    assert fake_hub.polled == ["c-pending"]
    row = json.loads(state.read_text())["pending"]
    assert row["status"] == "compile_pending" and "collect_error" not in row


def test_one_failing_job_is_recorded_and_the_rest_still_run(fake):
    fake_hub, state = fake
    hub_mod.collect()
    assert sorted(fake_hub.polled) == ["c-other", "c-pending"]       # terminal rows skipped
    rows = json.loads(state.read_text())
    assert rows["other"]["collect_error"].startswith("ConnectionError")
    assert "collect_error" not in rows["pending"]
    assert rows["done"] == ROWS["done"] and rows["failed"] == ROWS["failed"]


@pytest.mark.parametrize("row, terminal", [
    ({"status": "compile_failed"}, True),
    ({"status": "profile_failed"}, True),
    ({"status": "profiled"}, True),
    ({"status": "profiled", "inference": "i"}, False),                 # parity still pending
    ({"status": "profiled", "inference": "i", "numerics": {}}, True),
    ({"status": "profiled", "inference": "i", "inference_logs": "x"}, True),
    ({"status": "compile_pending"}, False),
    ({"status": "profile_pending"}, False),
])
def test_terminal_rule(row, terminal):
    assert hub_mod._terminal(row) is terminal
