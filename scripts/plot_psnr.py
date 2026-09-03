"""Combined PSNR-vs-iteration curves for every arm, with eval regime made explicit.

The point of this plot: numbers from runs scored on the LEAKED demo sets are not
comparable to runs scored on the clean sets (dehaze inflation ~+4.57 dB). Solid
lines = clean eval. Dashed/faded = leaked eval. Horizontal lines = references.
"""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/minura/fyp-adair-distill"
os.chdir(ROOT)

# (run dir glob, label, clean_eval?, color, linestyle, linewidth)
RUNS = [
    ("runs/b0v3_dfmg/*/*",      "B0V3-DFMG (freq block)", True,  "#C2185B", "-",  2.2),
    ("runs/b0v3_s2/*/*",        "B0V3 seed2 (control)",   True,  "#1565C0", "-",  1.8),
    ("runs/b0v3_s0_clean/*/*",  "B0V3 seed0 (paired ctl)",True,  "#2E7D32", "-",  1.8),
]

# clean-eval references
TEACHER = {"psnr_denoise": 31.2534, "psnr_derain": 38.6412, "psnr_dehaze": 30.0719, "psnr": 33.3222}
# GT-only B0V3 converged clean @90k -- the CORRECT target for these GT-only arms
CONVERGED = {"psnr_denoise": 30.649, "psnr_derain": 35.547, "psnr_dehaze": 29.167, "psnr": 31.788}

PANELS = [("psnr_denoise", "Denoise (BSD68)"), ("psnr_derain", "Derain (Rain100L)"),
          ("psnr_dehaze", "Dehaze (SOTS-clean)"), ("psnr", "Mean of 3 tasks")]

def load(gl):
    fs = sorted(glob.glob(os.path.join(gl, "history.json")), key=os.path.getmtime)
    if not fs:
        return None
    h = sorted(json.load(open(fs[-1])), key=lambda e: e["iteration"])
    return h

fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
fig.suptitle("PSNR vs training iteration — all arms\n"
             "clean eval only (rain100L / sots_clean / bsd68); leaked-eval runs excluded so the axes are not distorted",
             fontsize=12.5, y=0.985)

for ax, (key, title) in zip(axes.ravel(), PANELS):
    for gl, label, clean, color, ls, lw in RUNS:
        h = load(gl)
        if not h:
            continue
        xs = [e["iteration"] for e in h if e.get(key) is not None]
        ys = [e[key] for e in h if e.get(key) is not None]
        if not xs:
            continue
        ax.plot(xs, ys, ls, color=color, lw=lw, label=label,
                alpha=1.0 if clean else 0.45,
                marker="o" if clean else None, markersize=3)
    # references (clean-eval only)
    ax.axhline(TEACHER[key], color="#D32F2F", ls=":", lw=1.6,
               label=f"AdaIR teacher ({TEACHER[key]:.2f})")
    ax.axhline(CONVERGED[key], color="#00838F", ls=":", lw=1.6,
               label=f"B0V3 GT-only @90k clean ({CONVERGED[key]:.2f})")
    ax.set_title(title, fontsize=11.5, weight="bold")
    ax.set_xlabel("iteration")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

plt.tight_layout(rect=[0, 0, 1, 0.955])
out = "reports/figures/psnr_clean_arms.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=140)
print("wrote", out)

# --- numeric on-track check for the dehaze concern ---
print("\n=== is DFMG dehaze on track? (clean eval, iteration-matched) ===")
d = load("runs/b0v3_dfmg/*/*")
c = load("runs/b0v3_s2/*/*")
if d and c:
    dm = {e["iteration"]: e for e in d}
    cm = {e["iteration"]: e for e in c}
    print(f"  {'iter':>7} {'DFMG dh':>9} {'ctrl dh':>9} {'delta':>8}")
    for it in sorted(set(dm) & set(cm)):
        print(f"  {it:>7} {dm[it]['psnr_dehaze']:>9.3f} {cm[it]['psnr_dehaze']:>9.3f} "
              f"{dm[it]['psnr_dehaze']-cm[it]['psnr_dehaze']:>+8.3f}")
    last = max(dm)
    print(f"\n  DFMG dehaze @{last}: {dm[last]['psnr_dehaze']:.3f}")
    print(f"  converged clean target: {CONVERGED['psnr_dehaze']:.3f}  "
          f"(remaining {CONVERGED['psnr_dehaze']-dm[last]['psnr_dehaze']:+.3f} dB over "
          f"{90000-last:,} iters)")
    print(f"  teacher: {TEACHER['psnr_dehaze']:.3f}")
    print("\n=== PACE CHECK: achieved vs required dB/1k to hit the GT-only target ===")
    for k,name in (("psnr_denoise","denoise"),("psnr_derain","derain"),("psnr_dehaze","dehaze")):
        its=sorted(dm); a,b=6000,last
        if a in dm and b in dm:
            ach=(dm[b][k]-dm[a][k])/((b-a)/1000.0)
            req=(CONVERGED[k]-dm[b][k])/((90000-b)/1000.0)
            verdict="ON PACE" if ach>=req*0.95 else "BEHIND"
            print(f"  {name:<8} achieved {ach:+.4f} dB/1k | required {req:+.4f} dB/1k -> {verdict}")
