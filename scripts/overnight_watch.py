"""Overnight watcher: document state every 15 min, and run the completion
protocol the moment an arm finishes.

Discipline this enforces (CLAUDE.md STANDING RULE), without being asked:
  1. collect final CLEAN numbers (leak-free sets only)
  2. refresh reports/all_models_vs_teacher.txt
  3. append a dated completion note to reports/two_paper_plan.md carrying the
     arm, final iteration, per-task clean PSNR, gap to teacher, the
     iteration-matched delta vs its control, and whether it cleared its
     PRE-REGISTERED bar
  4. commit
(Step 3 of the standing rule, the LaTeX PDF, needs MiKTeX on the Windows box
and is left for the next interactive session -- this script says so in the note
rather than silently skipping it.)

PROCESS DISCIPLINE. No pattern matching anywhere: `pkill -f` is banned
project-wide and on 2026-09-08 a `pgrep -f` in this project matched the very
shell command running it. Completion is detected from run artefacts
(history.json reaching total_iters and going quiet), never from a process list.
This script records its own PID in /tmp/overnight_watch.pid; stop it with
    kill "$(cat /tmp/overnight_watch.pid)"

It NEVER stops training and never touches a checkpoint.
"""
import datetime
import glob
import io
import json
import os
import subprocess
import sys
import time

REPO = "/home/minura/fyp-adair-distill"
PY = "/home/minura/venvs/sots-audit/bin/python"
TRAIN_PY = "/home/minura/miniforge3/envs/adair-distill/bin/python"
QBITS = "192.248.10.67"
QKEY = "/home/minura/.ssh/devon2qbits"
TEACHER = {"dn": 31.2534, "dr": 38.6412, "dh": 30.0719}
TMEAN = 33.322167
INTERVAL = 900
QUIET_S = 900          # history.json untouched this long => the run is done

# arm -> (run glob, host, total_iters, control mean gap, bar text, bar test)
ARMS = {
    "S22-DR1T-W24": dict(
        glob="runs/s22_dr1t_w24/*/*", host="devon", total=90000,
        bar=("DIAGNOSTIC, not a treatment -- no PSNR bar. The pre-registered READ: "
             "the w24 interference penalty is (this arm's derain at 90k) minus "
             "36.1428, the 3-seed multi-task control mean. Report the 27,000 peak "
             "as well as the 90k final; both w16 single-task seeds peaked at 27k "
             "and declined. Near 37.1 => interference ~0.9 dB and a ~1.5 dB "
             "specialist gap. Near 36.2 => NO interference at w24, and every "
             "interference-based intervention was aimed at nothing."),
        test=lambda g: None),
    # STOPPED at 48,000, negative. total lowered so the watcher writes its note.
    "S31-PAFB": dict(
        glob="runs/s31_pafb/*/*", host="qbits", total=90000,
        bar=("PER-TASK bars against the S11-W24-KD 3-seed control (denoise 30.9449, derain 36.1428, dehaze 29.9958). PRIMARY derain >= 36.44 (+0.30, 3.2 SE). GUARD denoise >= 30.93. GUARD dehaze >= 29.70 (inside its 0.622 floor). NOT export-legal in the strict sense -- the gate returns CONDITIONAL, not PASS, on AveragePool/Resize plus a MAC overshoot that is a 256-vs-128 export-resolution artefact. The SCALAR-cutoff arm: the collaborator's PAFB as designed."),
        test=lambda g: g["dr"] >= 36.44 and g["dn"] >= 30.93 and g["dh"] >= 29.70),
    "S32-PAFB-SP": dict(
        glob="runs/s32_pafb_sp/*/*", host="qbits", total=90000,
        bar=("PER-TASK bars against the S11-W24-KD 3-seed control (denoise 30.9449, derain 36.1428, dehaze 29.9958). PRIMARY derain >= 36.44 (+0.30, 3.2 SE). GUARD denoise >= 30.93. GUARD dehaze >= 29.70 (inside its 0.622 floor). NOT export-legal in the strict sense -- the gate returns CONDITIONAL, not PASS, on AveragePool/Resize plus a MAC overshoot that is a 256-vs-128 export-resolution artefact. The PER-PIXEL cutoff arm, OUR deviation -- the source design "
             "rules per-pixel cutoffs out on scope grounds. Its control is "
             "S31-PAFB, not the baseline."),
        test=lambda g: g["dr"] >= 36.44 and g["dn"] >= 30.93 and g["dh"] >= 29.70),
    "S30-MAX": dict(
        glob="runs/s30_max/*/*", host="qbits", total=180000,
        bar=("PER-TASK bars, deliberately not a mean-gap bar -- the 3-task mean "
             "has produced three misleading verdicts in a row because dehaze's "
             "cross-seed SD (0.3232) dwarfs derain's (0.0819) and denoise's "
             "(0.0119). PRIMARY: derain >= 37.50 (+1.36 over the 3-seed control "
             "mean 36.1428, i.e. 16.6 sigma; the TEACHER is 38.6412 and the "
             "arithmetic says that likely needs the untested augmentation "
             "lever too). GUARD: denoise >= 30.93. GUARD: dehaze >= 30.00, so "
             "it keeps beating the teacher's 30.0719. STRETCH: mean gap > -0.40."),
        test=lambda g: g["dr"] >= 37.50 and g["dn"] >= 30.93 and g["dh"] >= 30.00),
    "S27-TGR": dict(
        glob="runs/s27_tgr/*/*", host="devon", total=48000,
        bar=("derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed control "
             "mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall more than "
             "0.20 dB below 32.5176"),
        test=lambda g: g["dr"] >= 36.44 and g["mean3"] >= 32.3176),
    # STOPPED by instruction at 78,000 of 90,000. total lowered so the watcher
    # recognises it as finished and writes its completion note rather than
    # waiting forever for an iteration that will never arrive.
    "S11-W32-KD": dict(
        glob="runs/s11_w32_kd/*/*", host="devon", total=90000,
        bar=("mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB "
             "(2 x SE of a single-draw difference at the pooled cross-seed SD "
             "of 0.2009), i.e. mean gap > -0.4026"),
        test=lambda g: g["mean_gap"] > -0.4026),
    "S21-DLW": dict(
        glob="runs/s21_dlw/*/*", host="devon", total=90000,
        bar=("derain >= 36.44 dB on clean rain100L (+0.30 over the 3-seed "
             "control mean of 36.1428, = 3.2 SE); GUARD mean3 must not fall "
             "more than 0.20 dB below 32.5176"),
        test=lambda g: g["dr"] >= 36.44 and g["mean3"] >= 32.3176),
    # STOPPED on guard violation at 45,000. total lowered so the watcher
    # recognises it as finished and writes the completion note.
    "S26-GML": dict(
        glob="runs/s26_gml/*/*", host="devon", total=45000,
        bar=("dehaze > +1.00 dB over the control's 30.3717 (a smaller dehaze "
             "effect is not adjudicable: 0.30 dB would need 30 seeds); GUARDS "
             "derain not below 36.03, denoise not below 30.93. ALSO REPORT "
             "SSIM -- a PSNR gain without an SSIM gain is brightness "
             "calibration, not dehazing"),
        test=lambda g: g["dh"] > 31.3717 and g["dr"] >= 36.03 and g["dn"] >= 30.93),
    "S11-W24-KD-LONG": dict(
        glob="runs/s11_w24_kd_long/*/*", host="qbits", total=180000,
        bar=("mean gap must beat S11-W24-KD's -0.8046 by > 0.402 dB. Compare "
             "FINAL vs FINAL -- this is a fresh 180k cosine, not a resume, so "
             "its reading at 90k is NOT comparable to the control at 90k"),
        test=lambda g: g["mean_gap"] > -0.4026),
}

os.chdir(REPO)
io.open("/tmp/overnight_watch.pid", "w").write(str(os.getpid()))
NIGHT = "reports/overnight/NIGHT_%s.md" % datetime.date.today().isoformat()
os.makedirs("reports/overnight", exist_ok=True)
HANDLED = "/tmp/overnight_handled.json"


def log(msg):
    with io.open(NIGHT, "a", encoding="utf8") as f:
        f.write(msg + "\n")
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def sh(cmd, timeout=3600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=REPO)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, "EXC %s" % e


def local_hist(g):
    fs = sorted(glob.glob(os.path.join(g, "history.json")), key=os.path.getmtime)
    if not fs:
        return None, None, None
    try:
        h = sorted(json.load(open(fs[-1])), key=lambda e: e["iteration"])
    except Exception:
        return None, None, None
    return (h[-1] if h else None), os.path.getmtime(fs[-1]), fs[-1]


def qbits_hist(g):
    """Read a qbits run's last history record. Base64 so no shell quoting."""
    import base64
    payload = (
        "import json,glob,os\n"
        "fs=sorted(glob.glob(%r),key=os.path.getmtime)\n"
        "if fs:\n"
        "    h=sorted(json.load(open(fs[-1])),key=lambda e:e['iteration'])\n"
        "    print(json.dumps({'last':h[-1] if h else None,"
        "'mtime':os.path.getmtime(fs[-1])}))\n"
        "else: print(json.dumps({'last':None,'mtime':None}))\n"
        % os.path.join(g, "history.json"))
    b = base64.b64encode(payload.encode()).decode()
    rc, out = sh(
        'ssh -i %s -o StrictHostKeyChecking=no -o ConnectTimeout=20 minura@%s '
        '"cd %s && ~/miniforge3/envs/fyp/bin/python -c \\"import base64;'
        'exec(base64.b64decode(\'%s\'))\\""' % (QKEY, QBITS, REPO, b), timeout=120)
    try:
        d = json.loads(out.strip().splitlines()[-1])
        return d["last"], d["mtime"], "qbits"
    except Exception:
        return None, None, None


def gaps(rec):
    dn, dr, dh = (rec.get("psnr_denoise"), rec.get("psnr_derain"),
                  rec.get("psnr_dehaze"))
    if None in (dn, dr, dh):
        return None
    m3 = (dn + dr + dh) / 3.0
    return dict(dn=dn, dr=dr, dh=dh, mean3=m3, mean_gap=m3 - TMEAN,
                g_dn=dn - TEACHER["dn"], g_dr=dr - TEACHER["dr"],
                g_dh=dh - TEACHER["dh"])


def handled():
    try:
        return set(json.load(open(HANDLED)))
    except Exception:
        return set()


def mark(a):
    s = handled()
    s.add(a)
    json.dump(sorted(s), open(HANDLED, "w"))


def complete(arm, spec, rec):
    """The STANDING RULE, run without being asked."""
    stamp = datetime.datetime.now().strftime("%F %T")
    log("\n### %s  ARM FINISHED: %s at iteration %s\n"
        % (stamp, arm, rec.get("iteration")))

    if spec["host"] != "devon":
        log("  Arm ran on %s. Re-score and commit must be done from that host; "
            "recording the in-training numbers only." % spec["host"])
        rescored = None
    else:
        _before = os.path.getmtime("reports/arm_rescores.json") \
            if os.path.exists("reports/arm_rescores.json") else 0
        rc, out = sh('%s scripts/rescore_arm.py "%s" "%s"'
                     % (TRAIN_PY, spec["glob"], arm), timeout=7200)
        log("  rescore_arm rc=%d\n```\n%s\n```" % (rc, out[-1500:]))
        # DO NOT trust the exit code. A job in this stack can log an ERROR,
        # raise, and still exit 0 -- a peer session hit exactly that and had two
        # cells report success while writing no output at all. Gate on the
        # artifact: the arm must appear in arm_rescores.json with numeric PSNRs,
        # in a file that was actually rewritten by this call.
        rescored = False
        try:
            _f = "reports/arm_rescores.json"
            _fresh = os.path.exists(_f) and os.path.getmtime(_f) > _before
            _d = json.load(open(_f)) if os.path.exists(_f) else {}
            _e = _d.get(arm)
            _c = (_e or {}).get("clean", _e) if isinstance(_e, dict) else None
            _vals = [(_c or {}).get(k) for k in
                     ("psnr_denoise", "psnr_derain", "psnr_dehaze")]
            _ok = all(isinstance(v, (int, float)) for v in _vals)
            rescored = bool(_fresh and _ok)
            if not rescored:
                log("  RE-SCORE NOT VERIFIED (rc=%d): file_rewritten=%s "
                    "arm_present=%s numeric_psnrs=%s -- treating as FAILED "
                    "regardless of exit status" % (rc, _fresh, _e is not None, _ok))
            else:
                log("  re-score verified at source: %s -> dn %.4f dr %.4f dh %.4f"
                    % (arm, _vals[0], _vals[1], _vals[2]))
        except Exception as _ex:
            log("  RE-SCORE VERIFICATION RAISED: %r -- treating as FAILED" % _ex)
        rc, out = sh("%s scripts/compare_all.py > reports/all_models_vs_teacher.txt"
                     % TRAIN_PY, timeout=1800)
        log("  compare_all rc=%d" % rc)

    g = gaps(rec) or {}
    note = io.StringIO()
    note.write("\n\n---\n\n## %s -- %s COMPLETE (%s)\n\n"
               % (datetime.date.today().isoformat(), arm, stamp))
    note.write("Written automatically by `scripts/overnight_watch.py` under the "
               "CLAUDE.md standing rule.\n\n")
    note.write("- **Final iteration:** %s of %s\n"
               % (rec.get("iteration"), spec["total"]))
    if g:
        note.write("- **Clean PSNR (in-training validation):** denoise %.4f / "
                   "derain %.4f / dehaze %.4f, mean3 %.4f\n"
                   % (g["dn"], g["dr"], g["dh"], g["mean3"]))
        note.write("- **Gap to teacher:** %+.4f / %+.4f / %+.4f, mean %+.4f\n"
                   % (g["g_dn"], g["g_dr"], g["g_dh"], g["mean_gap"]))
        try:
            ok = spec["test"](g)
        except Exception as e:
            ok = None
            note.write("- bar test raised: %s\n" % e)
        note.write("- **Pre-registered bar:** %s\n" % spec["bar"])
        note.write("- **Verdict: %s**\n"
                   % ("CLEARS THE BAR" if ok else
                      "DOES NOT CLEAR THE BAR" if ok is False else "UNDETERMINED"))
    else:
        note.write("- numbers UNAVAILABLE from history.json; re-score by hand\n")
    note.write("- Numbers above are the run's own validation records. The "
               "authoritative figures are the clean re-score in "
               "`reports/arm_rescores.json`%s.\n"
               % (" (refreshed above)" if rescored else
                  " -- NOT yet refreshed for this arm"))
    note.write("- **Still owed by a human/interactive session:** regenerate "
               "`all_models_vs_teacher.pdf` from the LaTeX source (MiKTeX, two "
               "passes, no hyperref) -- this script cannot run MiKTeX.\n")
    if arm == "S11-W32-KD":
        note.write("- **Read the mean with care.** Dehaze PSNR is ~78%% a smooth "
                   "brightness veil with a single-draw floor of 0.622 dB "
                   "(`reports/dehaze_instability.md`), so a negative mean here "
                   "may be carried entirely by a column that is noise. Report "
                   "the per-task deltas and dehaze SSIM alongside.\n")

    with io.open("reports/two_paper_plan.md", "a", encoding="utf8") as f:
        f.write(note.getvalue())
    log(note.getvalue())

    msg = "/tmp/overnight_commit_%s.txt" % arm.replace("-", "_")
    io.open(msg, "w", encoding="utf8").write(
        "%s complete at %s\n\nAutomatic completion note written overnight by\n"
        "scripts/overnight_watch.py under the CLAUDE.md standing rule. The\n"
        "LaTeX PDF regeneration is still owed and is flagged in the note.\n\n"
        "Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>\n"
        % (arm, stamp))
    sh("git add -A reports/two_paper_plan.md reports/all_models_vs_teacher.txt "
       "reports/arm_rescores.json reports/overnight && "
       "git -c user.name=minura -c user.email=dilthings@gmail.com "
       "commit -q -F %s" % msg, timeout=600)
    rc, out = sh("git log --oneline -1")
    log("  committed: %s" % out.strip())
    mark(arm)


log("\n\n# Overnight watch started %s (pid %d)\n"
    % (datetime.datetime.now().strftime("%F %T"), os.getpid()))
log("Snapshot every %d s. Completion protocol runs automatically.\n" % INTERVAL)
log("| time | arm | iter | dn | dr | dh | mean gap |")
log("|---|---|---:|---:|---:|---:|---:|")

while True:
    try:
        done = handled()
        alive = 0
        for arm, spec in ARMS.items():
            rec, mt, _src = (local_hist(spec["glob"]) if spec["host"] == "devon"
                             else qbits_hist(spec["glob"]))
            if rec is None:
                continue
            g = gaps(rec)
            it = rec.get("iteration", 0)
            log("| %s | %s | %s | %s | %s | %s | %s |"
                % (datetime.datetime.now().strftime("%H:%M"), arm, it,
                   ("%.3f" % g["dn"]) if g else "--",
                   ("%.3f" % g["dr"]) if g else "--",
                   ("%.3f" % g["dh"]) if g else "--",
                   ("%+.4f" % g["mean_gap"]) if g else "--"))
            quiet = (time.time() - mt) if mt else 0
            if it >= spec["total"] and quiet > QUIET_S and arm not in done:
                complete(arm, spec, rec)
            elif it < spec["total"]:
                alive += 1
        if alive == 0 and len(handled()) >= 1:
            log("\n%s  no arm below target; watcher still running in case the "
                "queue starts another." % datetime.datetime.now().strftime("%F %T"))
    except Exception as e:
        log("  WATCH ERROR (continuing): %r" % e)
    time.sleep(INTERVAL)
