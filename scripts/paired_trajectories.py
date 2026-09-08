"""Full paired trajectories for both live arms, with the control's own seed band."""
import glob, json, os, base64, subprocess, statistics as st
os.chdir("/home/minura/fyp-adair-distill")
TASKS = [("denoise","psnr_denoise"),("derain","psnr_derain"),("dehaze","psnr_dehaze")]

def h(p):
    f = sorted(glob.glob(p), key=os.path.getmtime)
    return {r["iteration"]: r for r in json.load(open(f[-1]))} if f else {}

def remote(run):
    pay=("import json,glob,os\n"
         "fs=sorted(glob.glob('runs/%s/*/*/history.json'),key=os.path.getmtime)\n"
         "print(json.dumps(json.load(open(fs[-1])) if fs else []))" % run)
    c=("cd /home/minura/fyp-adair-distill && ~/miniforge3/envs/fyp/bin/python -c "
       '"import base64;exec(base64.b64decode(\'%s\'))"' % base64.b64encode(pay.encode()).decode())
    try:
        o=subprocess.run(["ssh","-i",os.path.expanduser("~/.ssh/devon2qbits"),
                          "-o","StrictHostKeyChecking=no","-o","ConnectTimeout=15",
                          "minura@192.248.10.67",c],capture_output=True,text=True,timeout=60).stdout
        return {r["iteration"]:r for r in json.loads(o.strip().splitlines()[-1])
                if r.get("iteration") and r.get("psnr_dehaze") is not None}
    except Exception as e:
        print("  (qbits fetch failed: %s)"%str(e)[:50]); return {}

ctl, c1 = h("runs/s11_w24_kd/*/*/history.json"), h("runs/s11_w24_kd_s1/*/*/history.json")
for name, series in (("S20-FCASCADE", h("runs/s20_fcascade/*/*/history.json")),
                     ("S19-LFW", remote("s19_lfw"))):
    if not series:
        print("\n  %s: no data" % name); continue
    com = sorted(set(series) & set(ctl))
    print("\n  === %s  (%s iters, %d paired checkpoints) ===" % (name, "{:,}".format(max(series)), len(com)))
    means = []
    for t, k in TASKS:
        d = [series[i][k] - ctl[i][k] for i in com]
        band = [abs(ctl[i][k]-c1[i][k]) for i in com if i in c1]
        b = band[-1] if band else 0.0
        # trend over the second half
        half = d[len(d)//2:]
        slope = (half[-1]-half[0])/max(len(half)-1,1)
        print("   %-8s %s" % (t, "  ".join("%+.3f" % x for x in d)))
        print("            latest %+.4f | band +/-%.4f | %-12s | 2nd-half drift %+.4f/ckpt"
              % (d[-1], b, "OUTSIDE" if abs(d[-1])>b else "inside", slope))
        means.append(d[-1])
    print("   %-8s %+.4f  <-- 3-task mean" % ("MEAN", sum(means)/3))
