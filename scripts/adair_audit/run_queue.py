"""Experiment queue for S39-S46, sharing one GPU with other agents' jobs.

Fills free training slots (up to MAX_TRAINING across every checkout), and for each arm:
train (auto-resume) -> audit eval -> NPU export from trained EMA + submit -> archive. State is re-derived from disk on every pass, so
the runner is resumable: kill it, restart it, and it picks up where things stand.

SHARED-GPU RULES (see the plan, "Coordination rule"; VRAM-driven since 2026-09-23):
  * A launch needs the arm's measured footprint (need_mib) PLUS HEADROOM_MIB free -- and,
    while no teammate job is on the card, PLUS TEAM_RESERVE_MIB, so a teammate's waiting job
    can always start (see launch_need). The first queued arm that fits goes.
  * After a launch nothing else starts for LAUNCH_SETTLE_S, so the next decision sees the
    new job's full footprint. After a teammate's GPU job ends, nothing starts for GRACE_S,
    so their next job gets the memory it was using.
  * Backstop caps: MAX_TRAINING of this project's runs (any checkout, anything running
    `src.train.train`), MAX_ON_CARD jobs on the card in total.
  * Never signal any process. Children are started in their own session, so killing
    the runner never kills a training run.

Launch:  nohup setsid python -m scripts.adair_audit.run_queue >> runs/adair_v79/queue/run_queue.log 2>&1 &
Inspect: python -m scripts.adair_audit.run_queue --dry-run
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from src.utils.config import REPO_ROOT

PY = sys.executable
RUNS = REPO_ROOT / "runs" / "1p5b"
QUEUE_DIR = REPO_ROOT / "runs" / "adair_v79" / "queue"
LOCK = QUEUE_DIR / "run_queue.lock"

# VRAM decides what runs (user, 2026-09-23: "use a watcher for the VRAM and put the
# models"); the job caps are only a backstop against thrashing.
MAX_TRAINING = 2          # this project's runs at once (user 2026-09-28: "devon can run 2 jobs")
MAX_ON_CARD = 5           # all GPU jobs, teammates' included
# Measured footprints on this card (nvidia-smi, incl. CUDA context), rounded up:
# batch 8 x accum 4 -> 3.9 GB (S35); batch 16 x accum 2 -> 7.7 GB (S34), 8.0 GB (S36).
NEED_BY_BATCH = {8: 4500, 16: 8500}
HEADROOM_MIB = 1500       # always left free after a launch, for the other jobs' allocator spikes
# Kept free while no teammate job is on the card. On 2026-09-23 the queue filled the card
# (15.9 GB of ours) while Himeth's step 4 sat in a waiter needing 10 GB free -- invisible to
# nvidia-smi -- and our S35/S40/S39 were stopped by hand to make room. 10 GB is his
# waiter's threshold (FREE_MIB=10000 in run_hazenoise_step4_when_free.sh).
# 2026-09-28 (user: "devon can run 2 jobs"): 7000. The launch check uses the conservative
# NEED_BY_BATCH (8500) but a w24 bs16 run really takes ~6.9 GB, so with two of ours on the
# 24.5 GB card ~10.6 GB stays free -- still above that waiter's 10 GB.
TEAM_RESERVE_MIB = 7000
EVAL_MIB = 3000           # audit eval is inference-only
SETTLE_S = 120            # re-check the gates after this, so two waiters cannot both launch
LAUNCH_SETTLE_S = 600     # after a launch, let the job reach its full footprint first
GRACE_S = 1800            # a teammate's job just ended: leave its memory to their next job
MAX_RESUMES = 3
MAX_OOM_RETRIES = 3
HUB_POLL_S = 900          # AI Hub compile + profile takes 10-40 min; polling faster buys nothing
NPU_WAIT_S = 12 * 3600    # after the last arm, how long to keep collecting its device results

# (arm, audit/NPU name). Order = the plan's queue order.
ORDER = [
    ("S35-KD-FREQTEACHER", "s35_kd_freqteacher"),   # stopped at it 12000 on 2026-09-23; resumed first
    ("S39-FOCALFREQ", "s39_focalfreq"),
    ("S40-KD-TEACHERCTRL", "s40_kd_teacherctrl"),
    ("S41-KD-DEHAZESPEC", "s41_kd_dehazespec"),
    # moved here from elgin (user, 2026-09-27): S47-WAVSUB-ELGIN diverged at 16760
    ("S47-WAVSUB", "s47_wavsub"),
    ("S42-MDTA-DEC1", "s42_mdta_dec1"),
    # E1 of the encoder-block plan (reports/encoder_blocks/STATE_2026-09-28.md); ahead of the
    # S43-S46 continuations at the user's go-ahead, 2026-09-28
    ("S48-ENCKD", "s48_enckd"),
    ("S43-CONT-BASE", "s43_cont_base"),
    ("S44-CONT-MSE", "s44_cont_mse"),
    ("S45-CONT-KDDECAY", "s45_cont_kddecay"),
    ("S46-CONT-MSE-KDDECAY", "s46_cont_mse_kddecay"),
]
# Already-running arms whose results need the same post-processing once done.
CATCH_UP = [("S34-PAFB-V2", "s34_pafb_v2")]
CHAIN_SCRIPT = "chain_s34_s35.sh"
# Runs of this study that live in another checkout. Never started fresh from here: they
# are resumed if they stop early (S36 was SIGKILLed with its Codex session on 2026-09-23
# and resumed at the user's request) and archived when complete.
EXTERNAL = {
    "S36-ENERGY-PAFB": dict(
        root=Path("/home/minura/FYP/Workspace/Nuwan/s36-energy"), target=90000, need_mib=8500,
        name="s36_energy_pafb",           # audit/NPU name; scored with that checkout's model code
        env={"ADAIR_WEIGHTS": str(REPO_ROOT / "weights_stable" / "models")},
        log="runs/adair_v79/s36_train_v2.log"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# ---------------------------------------------------------------- process scan

def _cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return []
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a]


def _ppid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    # "pid (comm) state ppid ..." -- comm may itself contain spaces and parentheses
    return int(stat.rsplit(")", 1)[1].split()[1])


def proc_table() -> dict[int, tuple[int, list[str]]]:
    """pid -> (ppid, argv) for every process whose command line is readable."""
    table = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        argv, ppid = _cmdline(pid), _ppid(pid)
        if argv and ppid is not None:
            table[pid] = (ppid, argv)
    return table


def select_training(table: dict[int, tuple[int, list[str]]], exclude=()) -> list[dict]:
    """The MAIN `src.train.train` process of every run, from ANY checkout.

    Counting only this repo's processes would miss Codex's S36 in Nuwan/s36-energy.
    DataLoader workers are forked with the parent's argv, so a naive scan counts one
    run many times (S34 showed as 7 "jobs"); a process whose parent is itself a
    candidate is a worker and is dropped. Smoke runs are brief and hold no slot.
    """
    cands = {pid: argv for pid, (_, argv) in table.items()
             if "src.train.train" in argv and "--smoke" not in argv and pid not in exclude}
    procs = []
    for pid, argv in sorted(cands.items()):
        if table[pid][0] in cands:
            continue
        i = argv.index("--arm") + 1 if "--arm" in argv else None
        procs.append({"pid": pid, "arm": argv[i] if i is not None and i < len(argv) else "?"})
    return procs


def _runs_under(pid: int, roots: set[int], table) -> bool:
    seen = set()
    while pid in table and pid not in seen:
        if pid in roots:
            return True
        seen.add(pid)
        pid = table[pid][0]
    return pid in roots


def foreign_gpu_jobs(table, gpu: set[int], training: list[dict], runner: int) -> list[dict]:
    """GPU processes that are neither a `src.train.train` run nor this runner's own
    children -- e.g. Himeth's teacher fine-tune (`finetune_teacher_real.py`, 7.3 GB).
    Each takes a slot: the cap is on jobs sharing the card, whatever script they run."""
    roots = {p["pid"] for p in training}
    return [{"pid": pid, "cmd": " ".join(table.get(pid, (0, ["?"]))[1])[:90]}
            for pid in sorted(gpu)
            if not _runs_under(pid, roots, table) and not _runs_under(pid, {runner}, table)]


def chain_pending(table, training: list[dict]) -> bool:
    """chain_s34_s35.sh starts S35 in the slot S34 frees. Between S34's exit and S35's
    start that slot is reserved, or the runner and the chain could both launch into it."""
    alive = any(CHAIN_SCRIPT in " ".join(argv) for _, argv in table.values())
    return alive and not ({"S34-PAFB-V2", "S35-KD-FREQTEACHER"} & {p["arm"] for p in training})


def training_processes() -> list[dict]:
    return select_training(proc_table(), exclude={os.getpid(), os.getppid()})


def gpu_pids() -> set[int]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {int(x) for x in out.split() if x.strip().isdigit()}


def free_vram_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def card() -> dict:
    """Everything a launch decision needs, from one consistent scan."""
    table = proc_table()
    training = select_training(table, exclude={os.getpid(), os.getppid()})
    foreign = foreign_gpu_jobs(table, gpu_pids(), training, runner=os.getpid())
    reserved = chain_pending(table, training)
    ours = len(training) + int(reserved)
    return dict(training=training, foreign=foreign, reserved=reserved,
                ours=ours, used=ours + len(foreign), free=free_vram_mib())


def describe(c: dict) -> str:
    parts = [p["arm"] for p in c["training"]] + [f"GPU pid {f['pid']} ({f['cmd']})" for f in c["foreign"]]
    if c["reserved"]:
        parts.append("slot reserved for S35 by the chain")
    return (f"{c['ours']}/{MAX_TRAINING} project runs, {c['used']}/{MAX_ON_CARD} on the card "
            f"[{'; '.join(parts) or 'none'}], {c['free']} MiB free")


# ---------------------------------------------------------------- run state

def _arm_cfg(arm: str) -> dict:
    import yaml
    from src.train.train import ARMS
    return yaml.safe_load((REPO_ROOT / ARMS[arm]["config"]).read_text()) or {}


def _target_iters(arm: str) -> int:
    if arm in EXTERNAL:
        return EXTERNAL[arm]["target"]
    return int((_arm_cfg(arm).get("schedule") or {})["total_iters"])


def need_mib(arm: str) -> int:
    """VRAM an arm needs on this card, from its batch size (see NEED_BY_BATCH)."""
    if arm in EXTERNAL:
        return EXTERNAL[arm]["need_mib"]
    batch = int((_arm_cfg(arm).get("data") or {})["batch_size"])
    return NEED_BY_BATCH.get(batch, max(NEED_BY_BATCH.values()))


def _runs_dir(arm: str) -> Path:
    return EXTERNAL[arm]["root"] / "runs" / "1p5b" / arm if arm in EXTERNAL else RUNS / arm


def _train_log(arm: str) -> Path:
    if arm in EXTERNAL:
        return EXTERNAL[arm]["root"] / EXTERNAL[arm]["log"]
    return QUEUE_DIR / f"{arm}_train.log"


def run_state(arm: str) -> tuple[str, Path | None]:
    """One of: running, complete, diverged, resumable, absent.

    Completion is judged against the TRACKED config's total_iters, not the run's own
    copy -- `--smoke N` rewrites that to N, which once made a 3-iteration smoke run
    look finished.
    """
    if any(p["arm"] == arm for p in training_processes()):
        return "running", None
    target = _target_iters(arm)
    runs = sorted(_runs_dir(arm).glob(f"{arm}_seed0_*/"), reverse=True)
    for run in runs:
        m = run / "metrics.json"
        if m.exists():
            data = json.loads(m.read_text())
            if data.get("diverged"):
                return "diverged", run
            if int(data.get("iterations", 0)) >= target:
                return "complete", run
        if (run / "last.pth").exists():
            return "resumable", run
    return "absent", None


# ---------------------------------------------------------------- actions

def _fits(c: dict, need_mib: int, need_slot: bool) -> bool:
    if c["free"] < need_mib:
        return False
    return not need_slot or (c["ours"] < MAX_TRAINING and c["used"] < MAX_ON_CARD)


def wait_for_slot(need_mib: int, *, what: str, dry: bool, need_slot: bool = True) -> None:
    """`need_slot=False` is for inference-only work (audit eval): it runs in spare
    memory beside the training jobs, as the plan's Stage 0 scoring did."""
    if dry:
        return
    announced = False
    while True:
        c = card()
        if _fits(c, need_mib, need_slot):
            time.sleep(SETTLE_S)
            c = card()
            if _fits(c, need_mib, need_slot):
                log(f"go for {what}: {describe(c)}")
                return
        if not announced:
            log(f"waiting for {what} (need {need_mib} MiB{', a slot' if need_slot else ''}): {describe(c)}")
            announced = True
        time.sleep(180)


def _code_state(arm: str) -> Path:
    """Record the exact code a run launched with, as a patch applicable to HEAD.

    `create_run_dir` records only HEAD, and this work is largely UNCOMMITTED. `git diff
    HEAD` alone would also miss every UNTRACKED file -- the new arm YAMLs, pafb_v2.py,
    the new losses -- so those are appended as new-file diffs. `git apply` on a clean
    checkout of HEAD reproduces the tree.
    """
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    out = QUEUE_DIR / f"{arm}_code_state.patch"
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout
    head = git("rev-parse", "HEAD").strip()
    parts = [f"# HEAD {head}\n", git("diff", "HEAD", "--", "src", "configs", "scripts")]
    untracked = [f for f in git("ls-files", "--others", "--exclude-standard", "--",
                                "src", "configs", "scripts").splitlines()
                 if f and "__pycache__" not in f and not f.endswith(".pyc")]
    for f in untracked:
        parts.append(subprocess.run(["git", "diff", "--no-index", "--", "/dev/null", f],
                                    cwd=REPO_ROOT, capture_output=True, text=True).stdout)
    out.write_text("".join(parts))
    return out


def _training_env(extra: dict | None = None) -> dict:
    """The environment the controls trained in: the runner's PYTHONPATH (packages for
    the ONNX export only) is not passed on to training."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return {**env, **(extra or {})}


def launch(arm: str, state: str, run: Path | None) -> subprocess.Popen:
    """Start (or resume) an arm in its own session; never waits for it."""
    cmd = [PY, "-m", "src.train.train", "--arm", arm, "--seed", "0"]
    if state == "resumable":
        cmd += ["--resume", str(run / "last.pth"), "--resume-reason", "run_queue auto-resume"]
    if arm in EXTERNAL:
        spec = EXTERNAL[arm]
        if state != "resumable":
            raise RuntimeError(f"{arm} lives in {spec['root']}; this runner only resumes it")
        cwd, env, note = spec["root"], _training_env(spec["env"]), f"in {spec['root']}, its own code"
    else:
        cwd, env, note = REPO_ROOT, _training_env(), f"code state {_code_state(arm).name}"
    _train_log(arm).parent.mkdir(parents=True, exist_ok=True)
    fh = open(_train_log(arm), "a")
    log(f"{arm}: launching ({'resume of ' + run.name if state == 'resumable' else 'fresh'}), "
        f"needs {need_mib(arm)} MiB; {note}")
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                            start_new_session=True)


def launch_need(arm: str, c: dict) -> int:
    """Free MiB a launch requires: the arm's footprint plus headroom, and -- while no
    teammate job is on the card -- enough left over for a teammate's waiting job."""
    return need_mib(arm) + (HEADROOM_MIB if c["foreign"] else max(HEADROOM_MIB, TEAM_RESERVE_MIB))


def pick_launch(candidates: list[str], c: dict) -> str | None:
    """The first candidate, in priority order, that fits the card now."""
    for arm in candidates:
        if run_state(arm)[0] in ("absent", "resumable") and _fits(c, launch_need(arm, c), need_slot=True):
            return arm
    return None


def update_grace(seen: set[int], now: set[int], hold_until: float,
                 t: float) -> tuple[set[int], float, set[int]]:
    """A teammate's GPU job that disappeared starts a grace period, so their next job
    finds the memory it was using rather than an OOM."""
    gone = seen - now
    return now, (max(hold_until, t + GRACE_S) if gone else hold_until), gone


def archive_only(arm: str) -> None:
    """External runs are archived from here; their audit and device checks need the model
    code in their own checkout, not this one."""
    log(f"{arm}: complete; archiving (audit/NPU for it run from {EXTERNAL[arm]['root']})")
    subprocess.run([PY, "-m", "scripts.adair_audit.archive_students", "--arms", arm],
                   cwd=REPO_ROOT, check=False)


def _oom_at_startup(arm: str) -> bool:
    """An OOM before the `params:` line means the card was full, not that the arm is broken."""
    path = _train_log(arm)
    if not path.exists():
        return False
    tail = path.read_text(errors="replace")[-6000:]
    if "CUDA out of memory" not in tail:
        return False
    return "params:" not in tail.split("CUDA out of memory")[0][-3000:]


def post_process(arm: str, name: str, *, dry: bool) -> None:
    """Audit eval, NPU export+submit, archive -- each skipped if already done."""
    state, run = run_state(arm)
    if state != "complete":
        log(f"{arm}: not complete ({state}); post-processing deferred")
        return
    ckpt = run / "last.pth"
    audit = REPO_ROOT / "runs" / "adair_v79" / f"student_eval_{name}.json"
    if not audit.exists():
        if dry:
            log(f"[dry-run] {arm}: would audit-evaluate -> {audit.name}")
        else:
            wait_for_slot(EVAL_MIB + HEADROOM_MIB, what=f"audit eval {arm}", dry=dry, need_slot=False)
            subprocess.run([PY, "-W", "ignore", "-m", "scripts.adair_audit.student", name,
                            "--checkpoint", str(ckpt), "--evaluate"], cwd=REPO_ROOT, check=False)
    export = REPO_ROOT / "runs" / "adair_v79" / "export" / f"student_{name}" / "result.json"
    if not export.exists():
        if dry:
            log(f"[dry-run] {arm}: would export ONNX from EMA and submit to v79")
        else:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}       # export is graph capture, CPU
            subprocess.run([PY, "-W", "ignore", "-m", "scripts.adair_audit.student", name,
                            "--checkpoint", str(ckpt), "--submit"], cwd=REPO_ROOT, env=env, check=False)
    if dry:
        log(f"[dry-run] {arm}: would archive into Minura's workspace")
    else:
        subprocess.run([PY, "-m", "scripts.adair_audit.archive_students", "--arms", arm],
                       cwd=REPO_ROOT, check=False)


def collect_npu(arm_names: dict[str, str]) -> int:
    """Advance this queue's device jobs and refresh each arm's archive entry as its
    result lands; returns how many are still open.

    post_process only SUBMITS the compile. `hub collect` then submits the profile and
    parity jobs once the compile is done, and reads their results -- without this poll
    every manifest entry would stay at compile_pending.
    """
    from scripts.adair_audit.hub import STATE, _terminal
    if not STATE.exists():
        return 0
    rows = json.loads(STATE.read_text())
    open_ = {f"student_{n}": a for a, n in arm_names.items()
             if f"student_{n}" in rows and not _terminal(rows[f"student_{n}"])}
    if not open_:
        return 0
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([PY, "-m", "scripts.adair_audit.hub", "collect", "--name", *open_],
                   cwd=REPO_ROOT, env=env, check=False)
    rows = json.loads(STATE.read_text())
    still = 0
    for key, arm in open_.items():
        if _terminal(rows.get(key, {})):
            log(f"{arm}: device job finished ({rows[key].get('status')}); refreshing its archive entry")
            subprocess.run([PY, "-m", "scripts.adair_audit.archive_students", "--arms", arm],
                           cwd=REPO_ROOT, check=False)
        else:
            still += 1
    return still


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the derived plan and exit")
    ap.add_argument("--only", nargs="+", help="restrict to these arms")
    args = ap.parse_args()

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run_queue already holds the lock")

    log(f"start: {describe(card())}")
    arms = [(a, n) for a, n in ORDER if not args.only or a in args.only]
    names = dict(arms)

    if args.dry_run:
        for arm, name in arms:
            state, run = run_state(arm)
            action = {"complete": "post-process only", "diverged": "SKIP (diverged)",
                      "running": "wait for the running job", "resumable": f"resume {run.name if run else ''}",
                      "absent": "launch fresh"}[state]
            log(f"[dry-run] {arm:22s} {state:10s} -> {action}  (needs {need_mib(arm)} + "
                f"{HEADROOM_MIB} headroom, + {TEAM_RESERVE_MIB} team reserve if no teammate job runs)")
        for arm in EXTERNAL:
            log(f"[dry-run] external {arm:20s} {run_state(arm)[0]:10s} -> resume if it stops, archive when complete")
        log(f"[dry-run] launch = first arm whose need + {HEADROOM_MIB} MiB is free; backstop "
            f"{MAX_TRAINING} project runs / {MAX_ON_CARD} jobs on the card")
        for arm, name in CATCH_UP:
            log(f"[dry-run] catch-up {arm:22s} {run_state(arm)[0]:10s} -> post-process when complete")
        return

    # Fill the card by VRAM, reap finished arms, resume incomplete ones. Resumable
    # external runs (S36) come first: finishing a run beats starting one.
    pending = [a for a, _ in arms]
    children: dict[str, subprocess.Popen] = {}
    attempts = {a: 0 for a in [*pending, *EXTERNAL]}
    ooms = {a: 0 for a in [*pending, *EXTERNAL]}
    catch_up = dict(CATCH_UP)
    external_open = set(EXTERNAL)
    device_names = {**catch_up, **names, **{a: spec["name"] for a, spec in EXTERNAL.items()}}
    last_poll = 0.0
    hold_until = 0.0
    foreign_seen = {f["pid"] for f in card()["foreign"]}
    last_wait = None
    while pending or children or external_open:
        c = card()
        foreign_seen, hold_until, gone = update_grace(
            foreign_seen, {f["pid"] for f in c["foreign"]}, hold_until, time.time())
        if gone:
            log(f"teammate GPU job(s) {sorted(gone)} ended; no launches for {GRACE_S // 60} min "
                f"so their next job gets the memory")

        # S34/S35 finish on their own chain; score them as soon as each is done.
        for arm in list(catch_up):
            if run_state(arm)[0] == "complete":
                post_process(arm, catch_up.pop(arm), dry=False)

        for arm, proc in list(children.items()):
            if proc.poll() is None:
                continue
            del children[arm]
            state, _ = run_state(arm)
            log(f"{arm}: exited with code {proc.returncode}; state {state}")
            if state == "complete":
                if arm in EXTERNAL:
                    archive_only(arm)
                    external_open.discard(arm)
                else:
                    post_process(arm, names[arm], dry=False)
            elif state in ("resumable", "absent") and _oom_at_startup(arm) and ooms[arm] < MAX_OOM_RETRIES:
                ooms[arm] += 1
                log(f"{arm}: OOM at startup ({ooms[arm]}/{MAX_OOM_RETRIES}); re-queued")
                if arm not in EXTERNAL:
                    pending.insert(0, arm)
            elif state == "resumable" and attempts[arm] < MAX_RESUMES:
                log(f"{arm}: incomplete; will resume ({attempts[arm]}/{MAX_RESUMES} resumes used)")
                if arm not in EXTERNAL:
                    pending.insert(0, arm)
            else:
                log(f"{arm}: FAILED (state {state}); see {_train_log(arm)}")
                external_open.discard(arm)

        for arm in list(external_open):
            if arm in children:
                continue
            state, run = run_state(arm)
            if state == "complete":
                archive_only(arm)
                external_open.discard(arm)
            elif state in ("diverged", "absent") or (state == "resumable" and attempts[arm] >= MAX_RESUMES):
                log(f"{arm}: {state}; no longer watched")
                external_open.discard(arm)

        # Arms already finished elsewhere need no slot.
        for arm in list(pending):
            state, run = run_state(arm)
            if state == "complete":
                pending.remove(arm)
                log(f"{arm}: already complete ({run.name})")
                post_process(arm, names[arm], dry=False)
            elif state == "diverged":
                pending.remove(arm)
                log(f"{arm}: DIVERGED ({run.name}); not retrying")

        candidates = [a for a in sorted(external_open)
                      if a not in children and run_state(a)[0] == "resumable"]
        candidates += [a for a in pending if a not in children]
        if candidates:
            holding = time.time() < hold_until
            arm = None if holding else pick_launch(candidates, c)
            if arm:
                time.sleep(SETTLE_S)                  # let a just-started job claim memory
                c = card()
                state, run = run_state(arm)
                if state in ("absent", "resumable") and _fits(c, launch_need(arm, c), need_slot=True):
                    if arm in pending:
                        pending.remove(arm)
                    if state == "resumable":
                        attempts[arm] += 1
                    children[arm] = launch(arm, state, run)
                    hold_until = time.time() + LAUNCH_SETTLE_S
                    last_wait = None
                    continue
            why = (f"holding until {time.strftime('%T', time.localtime(hold_until))}" if holding
                   else "nothing fits")
            if (why, candidates[0]) != last_wait:
                log(f"waiting ({why}): {describe(c)}; next {candidates[0]} needs "
                    f"{launch_need(candidates[0], c)} MiB free")
                last_wait = (why, candidates[0])
        if time.time() - last_poll >= HUB_POLL_S:
            collect_npu(device_names)
            last_poll = time.time()
        time.sleep(180)

    for arm, name in catch_up.items():
        post_process(arm, name, dry=False)
    deadline = time.time() + NPU_WAIT_S
    while (still := collect_npu(device_names)) and time.time() < deadline:
        log(f"waiting on {still} device job(s)")
        time.sleep(HUB_POLL_S)
    log("queue complete")


if __name__ == "__main__":
    main()
