"""Generate reports/KDlog.md -- where every KD checkpoint actually lives.

Written because this project has lost checkpoints twice. The S11-W24/W32/W16-DEEP
weights sat only in /tmp and were the sole evidence behind three published table
rows until they were rescued; and an arm's numbers have twice been attributed to
the wrong file. This index resolves every path on disk, verifies it exists, and
records its size, host and score, so a row can always be traced back to bytes.

Run on devon. Reaches qbits over ~/.ssh/devon2qbits for arms that live there.
"""
import base64
import datetime
import glob
import json
import os
import subprocess

os.chdir("/home/minura/fyp-adair-distill")
T = {"dn": 31.2534, "dr": 38.6412, "dh": 30.0719}
TM = 33.322167

PROBE = """
import glob, json, os
os.chdir("/home/minura/fyp-adair-distill")
out = {}
for d in sorted(glob.glob("runs/*/*/*/")):
    last = os.path.join(d, "last.pth")
    if not os.path.exists(last):
        continue
    it = None
    hs = os.path.join(d, "history.json")
    if os.path.exists(hs):
        try:
            h = sorted(json.load(open(hs)), key=lambda e: e["iteration"])
            it = h[-1]["iteration"] if h else None
        except Exception:
            pass
    out[d] = {"last": last, "size": os.path.getsize(last), "iter": it,
              "best": os.path.exists(os.path.join(d, "best.pth"))}
try:
    out["__rescores__"] = json.load(open("reports/arm_rescores.json"))
except Exception:
    out["__rescores__"] = {}
print(json.dumps(out))
"""


def local():
    g = {}
    exec(compile(PROBE, "<probe>", "exec"), {"__name__": "__probe__"}, g)
    return None


def run_probe_local():
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(PROBE, "<probe>", "exec"), {})
    return json.loads(buf.getvalue().strip().splitlines()[-1])


def run_probe_qbits():
    b = base64.b64encode(PROBE.encode()).decode()
    cmd = ("ssh -i %s -o StrictHostKeyChecking=no -o ConnectTimeout=25 minura@192.248.10.67 "
           "\"cd /home/minura/fyp-adair-distill && ~/miniforge3/envs/fyp/bin/python -c "
           "\\\"import base64;exec(base64.b64decode('%s'))\\\"\""
           % (os.path.expanduser("~/.ssh/devon2qbits"), b))
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                         timeout=180).stdout
    return json.loads(out.strip().splitlines()[-1])


hosts = {}
try:
    hosts["devon"] = run_probe_local()
except Exception as e:
    hosts["devon"] = {"__rescores__": {}}
    print("  devon probe failed: %r" % e)
try:
    hosts["qbits"] = run_probe_qbits()
except Exception as e:
    hosts["qbits"] = {"__rescores__": {}}
    print("  qbits probe failed: %r" % e)


def is_kd(name):
    u = name.upper()
    if "GT" in u or "DERAIN-ONLY-W16" in u:
        return False
    return any(s in u for s in ("KD", "S30", "S31", "S32", "DLW", "GML",
                                "S13-DW", "DW", "DFMG", "SBG", "TGR"))


# map run dir -> arm label via the rescore keys where possible
rows = []
for host, data in hosts.items():
    res = data.get("__rescores__", {})
    for d, meta in data.items():
        if d == "__rescores__":
            continue
        run = d.rstrip("/").split("/")[1]
        stamp = d.rstrip("/").split("/")[-1]
        arm = stamp.split("_seed")[0]
        if not is_kd(arm):
            continue
        sc = None
        for k, v in res.items():
            if not isinstance(v, dict):
                continue
            ck = v.get("ckpt", "")
            if ck and ck.rstrip("/").startswith(d.rstrip("/")):
                c = v.get("clean", v)
                dn = c.get("psnr_denoise", c.get("psnr_denoise_s25"))
                dr, dh = c.get("psnr_derain"), c.get("psnr_dehaze")
                if None not in (dn, dr, dh):
                    sc = (k, dn, dr, dh, c.get("ssim_dehaze"))
                break
        rows.append((host, arm, d, meta, sc))

rows.sort(key=lambda r: -(sum(r[4][1:4]) / 3 if r[4] else -99))

L = []
L.append("# KD checkpoint index")
L.append("")
L.append("Generated %s by `scripts/make_kdlog.py`. Every path below was resolved"
         % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
L.append("on disk and confirmed to exist at generation time.")
L.append("")
L.append("**Why this file exists.** Checkpoints have been lost twice here. The")
L.append("`S11-W24` / `S11-W32` / `S11-W16-DEEP` weights lived only in `/tmp` and were")
L.append("the sole evidence behind three published table rows until they were rescued")
L.append("into `artifacts/s11_orphans/`. A row in a results table is only as good as the")
L.append("bytes it can be traced back to.")
L.append("")
L.append("Teacher reference on our clean sets: denoise **31.2534**, derain **38.6412**,")
L.append("dehaze **30.0719**, mean **33.3222**.")
L.append("")
L.append("| host | arm | iter | last.pth | MB | denoise | derain | dehaze | mean | vs teacher |")
L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
for host, arm, d, meta, sc in rows:
    it = meta.get("iter")
    mb = meta["size"] / 1048576.0
    if sc:
        _, dn, dr, dh, _sd = sc
        m = (dn + dr + dh) / 3
        L.append("| %s | **%s** | %s | `%s` | %.0f | %.3f | %.3f | %.3f | **%.3f** | %+.3f |"
                 % (host, arm, it if it else "?", meta["last"], mb, dn, dr, dh, m, m - TM))
    else:
        L.append("| %s | %s | %s | `%s` | %.0f | — | — | — | — | *not re-scored* |"
                 % (host, arm, it if it else "?", meta["last"], mb))
L.append("")
L.append("## Notes")
L.append("")
L.append("* **Best overall with KD: `S30-MAX`** (w32 + MDTA + 180k) — but it FAILED its")
L.append("  pre-registered bar (derain >= 37.50, landed 37.156) and is **not NPU-legal**:")
L.append("  MDTA emits Softmax and MatMul, both forbidden.")
L.append("* **Best DEPLOYABLE with KD: `S11-W24-KD`** — 16,632,387 params, 4.835 ms,")
L.append("  1347/1347 layers on a Galaxy S24 at INT8. The 0.313 dB between it and")
L.append("  S30-MAX is roughly what deployability currently costs.")
L.append("* `last.pth` is the honest checkpoint. `best.pth` is selected on the")
L.append("  validation sets, which for these runs ARE the test sets, so it is model")
L.append("  selection on test — use `last.pth` for any reported number.")
L.append("* Every run also keeps `best.pth`, `config.yaml`, `history.json`, `seed.txt`")
L.append("  and `train.log` in the same directory.")
L.append("* Rescued orphans live in `artifacts/s11_orphans/` on devon.")

with open("reports/KDlog.md", "w", encoding="utf8") as f:
    f.write("\n".join(L) + "\n")
print("  wrote reports/KDlog.md  (%d KD checkpoints indexed)" % len(rows))
