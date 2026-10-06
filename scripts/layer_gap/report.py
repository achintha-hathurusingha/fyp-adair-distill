"""Render audit tables and figures from immutable per-phase JSON results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.layer_gap.injection import MAP, ORDER
from scripts.layer_gap.representations import LEVELS, STAGES
from src.utils.config import REPO_ROOT

R=REPO_ROOT/"reports/layer_gap"
SITES={"intro":"encoder_level1","enc0":"encoder_level1",
       "enc1":"encoder_level2","enc2":"encoder_level3","enc3":"latent",
       "middle":"latent","dec0":"decoder_level3","dec1":"decoder_level2",
       "dec2":"decoder_level1","dec3":"refinement","pre_ending":"refinement"}
TASKS=("derain","denoise15","denoise25","denoise50","dehaze")


def load(name):
    return json.loads((R/name).read_text())


def figpath(name):
    p=R/name
    if p.exists():
        raise FileExistsError(p)
    return p


def charts(reps,inj,native,exact):
    for model,rep in reps.items():
        for task in TASKS:
            a=np.array(exact[model]["tasks"][task]["cka"] if model in exact and task in exact[model]["tasks"]
                       else rep["task"][task]["cka"])
            fig,ax=plt.subplots(figsize=(11,7))
            im=ax.imshow(a,vmin=0,vmax=1,cmap="viridis",aspect="auto")
            ax.set_xticks(range(len(LEVELS)),LEVELS,rotation=55,ha="right")
            ax.set_yticks(range(len(STAGES)),STAGES)
            ax.set_title(f"{model} vs AdaIR linear CKA — {task}")
            fig.colorbar(im,ax=ax,label="CKA")
            fig.tight_layout()
            fig.savefig(figpath(f"cka_{model}_{task}.png"),dpi=150)
            plt.close(fig)
    rep=reps["S48"]
    x=np.arange(len(STAGES))
    for task in ("derain","denoise25","dehaze"):
        source=native.get("S48",{}).get("tasks",{}).get(task)
        student=source["student"] if source else rep["task"][task]["student"]
        teacher=source["teacher"] if source else rep["task"][task]["teacher"]
        fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
        for ax,key,title in ((axes[0],"clean" if source else "clean_readout_psnr","Clean image"),
                             (axes[1],"layer" if source else "layer_readout_psnr","Degradation layer")):
            sv=[student[s][key] for s in STAGES]
            tv=[teacher[SITES[s]][key] for s in STAGES]
            ax.bar(x-.2,sv,.4,label="S48")
            ax.bar(x+.2,tv,.4,label="AdaIR aligned level")
            ax.set_ylabel("Held-out PSNR, dB")
            ax.set_title(title)
            ax.legend()
        axes[-1].set_xticks(x,STAGES,rotation=45,ha="right")
        fig.suptitle(f"{'Native-resolution' if source else '8×8'} ridge readouts — {task}")
        fig.tight_layout()
        fig.savefig(figpath(f"readout_{task}.png"),dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
        energy_student=rep["task"][task]["student"]
        energy_teacher=rep["task"][task]["teacher"]
        sv=np.array([energy_student[s]["mean_activation_energy"] for s in STAGES])
        tv=np.array([energy_teacher[SITES[s]]["mean_activation_energy"] for s in STAGES])
        axes[0].bar(x-.2,sv,.4,label="S48");axes[0].bar(x+.2,tv,.4,label="AdaIR")
        axes[0].set_yscale("log");axes[0].set_ylabel("Mean squared activation")
        axes[0].legend()
        axes[1].bar(x-.2,[energy_student[s]["effective_rank"] for s in STAGES],.4)
        axes[1].bar(x+.2,[energy_teacher[SITES[s]]["effective_rank"] for s in STAGES],.4)
        axes[1].set_ylabel("Channel participation rank")
        axes[1].set_xticks(x,STAGES,rotation=45,ha="right")
        fig.suptitle(f"Feature energy and rank — {task}")
        fig.tight_layout();fig.savefig(figpath(f"energy_{task}.png"),dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,5))
        colors=("#4477AA","#EEBB55","#CC6677")
        for offset,data,who in ((-.19,energy_student,"S48"),(.19,energy_teacher,"AdaIR")):
            bottom=np.zeros(len(STAGES))
            for band,color in enumerate(colors):
                values=[data[s if who=="S48" else SITES[s]]["spectral_fraction"][band]
                        for s in STAGES]
                ax.bar(x+offset,values,.36,bottom=bottom,color=color,
                       label=("low","mid","high")[band] if who=="S48" else None)
                bottom+=np.array(values)
        ax.set_xticks(x,STAGES,rotation=45,ha="right")
        ax.set_ylim(0,1);ax.set_ylabel("Feature spectral energy fraction")
        ax.set_title(f"Feature radial bands — {task}; left S48, right AdaIR")
        ax.legend();fig.tight_layout()
        fig.savefig(figpath(f"spectral_{task}.png"),dpi=150);plt.close(fig)
    probes=rep["probes"]
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for ax,key,title in ((axes[0],"rain_fraction","Rain streak fraction, CV R²"),
                         (axes[1],"task","Task, CV accuracy"),
                         (axes[2],"sigma","Noise σ, CV accuracy")):
        vals=[probes[s][key].get("r2",probes[s][key].get("accuracy")) for s in STAGES]
        tvals=[probes[SITES[s]][key].get("r2",probes[SITES[s]][key].get("accuracy")) for s in STAGES]
        ax.bar(x-.2,vals,.4,label="S48");ax.bar(x+.2,tvals,.4,label="AdaIR")
        ax.set_ylabel(title);ax.legend()
    axes[-1].set_xticks(x,STAGES,rotation=45,ha="right")
    fig.tight_layout();fig.savefig(figpath("probes_S48.png"),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    sites=list(ORDER)
    for ax,key,title in ((axes[0],"matched_gain","Matched − baseline"),
                         (axes[1],"control_subtracted_gain","Matched − mismatched control")):
        for i,task in enumerate(("derain","denoise25","dehaze")):
            vals=[inj[s]["evaluation"][task][key] if s in inj else np.nan for s in sites]
            ax.bar(np.arange(len(sites))+(i-1)*.25,vals,.25,label=task)
        ax.axhline(0,color="black",lw=.8)
        ax.set_ylabel(title+", dB")
        ax.legend()
    axes[-1].set_xticks(np.arange(len(sites)),sites,rotation=45,ha="right")
    fig.tight_layout();fig.savefig(figpath("injection_gain.png"),dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for i,(key,title) in enumerate((("matched_gain","Matched − baseline"),
                                     ("control_gain","Mismatched − baseline"),
                                     ("control_subtracted_gain","Matched − mismatched"))):
        vals=[inj[s]["evaluation"]["derain"][key] if s in inj else np.nan for s in sites]
        ax.bar(np.arange(len(sites))+(i-1)*.26,vals,.26,label=title)
    ax.axhline(0,color="black",lw=.8)
    ax.set_xticks(np.arange(len(sites)),sites,rotation=45,ha="right")
    ax.set_ylabel("Rain100L gain, dB")
    ax.set_title("Frozen-S48 teacher-feature injection — Rain100L")
    ax.legend();fig.tight_layout();fig.savefig(figpath("injection_rain.png"),dpi=150);plt.close(fig)


def main():
    sanity={k:load(f"sanity_{k}.json") for k in ("S48","teacher")}
    budget={k:load(f"gap_budget_{k}.json")["tasks"] for k in ("S48","S47","S11","S54","teacher")}
    comp=load("gap_budget_comparison.json")["comparisons"]
    ci=load("paired_ci.json")["results"]
    reps={k:load(f"representations_{k}.json") for k in ("S48","S47","S11","S54")}
    native={k:load(f"native_readout_{k}.json") for k in ("S48","S47","S11","S54")
            if (R/f"native_readout_{k}.json").exists()}
    exact={k:load(f"cka_exact_{k}.json") for k in ("S48","S47","S11","S54")
           if (R/f"cka_exact_{k}.json").exists()}
    ablate=load("frequency_ablation.json")
    scaled=load("frequency_ablation_scaled.json") if (R/"frequency_ablation_scaled.json").exists() else None
    inj={s:load(f"injection_{s}.json") for s in ORDER if (R/f"injection_{s}.json").exists()}
    charts(reps,inj,native,exact)
    lines=["# AdaIR ↔ student layer gap audit","",
           "## Protocol and sanity gate","",
           "The frozen AdaIR `all_in_one` checkpoint and four students were evaluated with the trainer's dataset builder. Student parameters came from checkpoint EMA, as in `rescore_all.py`; S54 is a 30k continuation of S48. The SOTS GT haze-score threshold ≤0.15 is provisional; it selects 91 of 424 images. All PSNRs are per-image means under `ADAIR_DEFAULT`.","",
           "| Model | Rain100L | BSD68 σ25 | Full SOTS | Gate |","|---|---:|---:|---:|---|"]
    for name in ("S48","teacher"):
        ss=sanity[name]["scores"]
        dn=f"{ss['denoise25']['psnr']:.6f}" if "denoise25" in ss else "—"
        lines.append(f"| {name} | {ss['derain']['psnr']:.6f} | {dn} | {ss['dehaze']['psnr']:.6f} | {'PASS' if sanity[name]['pass'] else 'FAIL'} |")
    lines += ["","## A1. Output gap budget","",
              "Negative ΔPSNR means the student trails AdaIR. Haze uses only the provisional clear-GT subset; all other sets are complete.","",
              "| Model | Rain100L | BSD σ15 | BSD σ25 | BSD σ50 | Clear-GT SOTS |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ("teacher","S48","S47","S11","S54"):
        row=[f"{budget[name][task]['mean_psnr']:.3f}" for task in TASKS]
        lines.append(f"| {name} | "+" | ".join(row)+" |")
    lines += ["","| Student | Rain ΔPSNR | Rain extra low/mid/high error | Rain streak error share | σ25 ΔPSNR | σ25 extra low/mid/high | Clear-GT haze ΔPSNR | Haze DC error share |",
              "|---|---:|---|---:|---:|---|---:|---:|"]
    for name in ("S48","S47","S11","S54"):
        c=comp[name];b=budget[name]
        fmt=lambda t:" / ".join(f"{c[t]['extra_band_fraction_of_net_difference'][k]*100:.1f}%" for k in ("low","mid","high"))
        lines.append(f"| {name} | {c['derain']['psnr_minus_teacher']:+.3f} | {fmt('derain')} | {b['derain']['region']['marked_error_fraction']*100:.1f}% | {c['denoise25']['psnr_minus_teacher']:+.3f} | {fmt('denoise25')} | {c['dehaze']['psnr_minus_teacher']:+.3f} | {b['dehaze']['dc_fraction']*100:.1f}% |")
    lines += ["","### Full radial error budget", "",
              "| Student | Set | ΔPSNR | Student low/mid/high error | Teacher low/mid/high error | Signed Δ band energy, low/mid/high |",
              "|---|---|---:|---|---|---|"]
    for name in ("S48","S47","S11","S54"):
        for task in TASKS:
            s=budget[name][task];t=budget["teacher"][task];c=comp[name][task]
            sf="/".join(f"{s['band_error_fraction'][k]*100:.1f}%" for k in ("low","mid","high"))
            tf="/".join(f"{t['band_error_fraction'][k]*100:.1f}%" for k in ("low","mid","high"))
            ef="/".join(f"{c['extra_band_error_energy'][k]:+.0f}" for k in ("low","mid","high"))
            lines.append(f"| {name} | {task} | {c['psnr_minus_teacher']:+.3f} | {sf} | {tf} | {ef} |")
    lines += ["","### Paired image uncertainty", "",
              "| Student | Rain ΔPSNR 95% CI | σ25 ΔPSNR 95% CI | Clear-GT haze ΔPSNR 95% CI |",
              "|---|---:|---:|---:|"]
    for name in ("S48","S47","S11","S54"):
        cells=[]
        for task in ("derain","denoise25","dehaze"):
            lo,hi=ci[name][task]["bootstrap_95_ci"]
            cells.append(f"[{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {name} | "+" | ".join(cells)+" |")
    lines += ["","Intervals use 10,000 paired image bootstrap resamples. Spectral band energies are summed over image pixels and colour channels, so their signed student−teacher differences weight large images more heavily than mean per-image PSNR. A negative value means the student has less total error energy in that band; S54's haze total is lower even though its mean PSNR is 0.140 dB lower. The compact percentage columns above are used only for rain and σ25, whose three signed differences are positive. Rain streak pixels are `max_RGB |input−GT| > 8/255`, dilated 3×3. Denoise texture is the top 30% of 7×7 local GT variance. Haze DC is the spatial mean error per colour channel; residual is the remainder.","",
              "### Region error", "",
              "| Model | Rain streak MSE | Rain rest MSE | σ25 texture MSE | σ25 flat MSE | Haze DC / residual fraction |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ("teacher","S48","S47","S11","S54"):
        b=budget[name]
        lines.append(f"| {name} | {b['derain']['region']['marked_mse']:.6g} | {b['derain']['region']['rest_mse']:.6g} | {b['denoise25']['region']['marked_mse']:.6g} | {b['denoise25']['region']['rest_mse']:.6g} | {b['dehaze']['dc_fraction']*100:.1f}% / {(1-b['dehaze']['dc_fraction'])*100:.1f}% |")
    lines += ["","## A2–A3. Stage alignment, readout and activation", "",
              "The complete 11×11 CKA matrices are in `cka_exact_*.json`: 40 centred 256×256 crops per task, teacher pooled or bilinearly enlarged to each student stage's resolution, then both pooled to 8×8 for 2,560 matched rows. Stage energy and probes are in `representations_*.json`. Ridge fits on the first 20 images and tests on the last 20. The `native_readout_*.json` pass uses 512 sampled rows per fitting image, then all native-resolution stage pixels on test images, following `diag_decoder.py`. Channel effective rank is the covariance participation ratio, averaged per image. `dec3` and `pre_ending` resolve to the same S48 tensor because no module separates the last gate from `ending`.","",
              "| S48 stage | Teacher level | Rain CKA | σ25 CKA | Haze CKA | Rain clean readout S/T | Rain degradation readout S/T | Rain rank S/T |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    r=reps["S48"]
    for i,s in enumerate(STAGES):
        level=SITES[s];j=LEVELS.index(level)
        dr=r["task"]["derain"]
        cka=[exact["S48"]["tasks"][t]["cka"][i][j] if "S48" in exact else r["task"][t]["cka"][i][j]
             for t in ("derain","denoise25","dehaze")]
        sv=dr["student"][s];tv=dr["teacher"][level]
        if "S48" in native:
            snative=native["S48"]["tasks"]["derain"]["student"][s]
            tnative=native["S48"]["tasks"]["derain"]["teacher"][level]
            clean=f"{snative['clean']:.1f}/{tnative['clean']:.1f}"
            layer=f"{snative['layer']:.1f}/{tnative['layer']:.1f}"
        else:
            clean=f"{sv['clean_readout_psnr']:.1f}/{tv['clean_readout_psnr']:.1f}"
            layer=f"{sv['layer_readout_psnr']:.1f}/{tv['layer_readout_psnr']:.1f}"
        lines.append(f"| {s} | {level} | "+" | ".join(f"{v:.3f}" for v in cka)+f" | {clean} | {layer} | {sv['effective_rank']:.1f}/{tv['effective_rank']:.1f} |")
    lines += ["","### Feature spectrum (Rain100L crops)","",
              "| S48 stage / AdaIR level | S48 low/mid/high | AdaIR low/mid/high | S48 energy / AdaIR energy |",
              "|---|---|---|---:|"]
    for s in STAGES:
        level=SITES[s]
        sv=r["task"]["derain"]["student"][s]
        tv=r["task"]["derain"]["teacher"][level]
        sf="/".join(f"{v*100:.1f}%" for v in sv["spectral_fraction"])
        tf="/".join(f"{v*100:.1f}%" for v in tv["spectral_fraction"])
        lines.append(f"| {s} / {level} | {sf} | {tf} | {sv['mean_activation_energy']:.3g} / {tv['mean_activation_energy']:.3g} |")
    lines += ["","The `energy_*.png` charts show mean squared activation and rank by stage. All tasks, students and teacher levels have native feature spectral fractions in the JSON. Raw activation energy depends on channel scale and is descriptive, not a direct capacity score.","",
              "![S48 derain CKA](cka_S48_derain.png)","",
              "![S48 derain native readouts](readout_derain.png)","",
              "![S48 derain feature energy](energy_derain.png)","",
              "![S48 derain feature spectral bands](spectral_derain.png)","",
              "## A4. Degradation knowledge", "",
              "Five-fold image-level cross-validation on GAP features from 40 images per task (200 records: three noise sigmas, rain, haze). Classification reports accuracy (majority-task chance 0.60; three-sigma chance 0.33); regression reports R². Repeated BSD scenes across σ are split as separate records, so sigma accuracy should be read as a probe of accessible noise strength, not cross-scene generalisation.","",
              "| Stage | Task acc S/T | Sigma acc S/T | Rain fraction R² S/T | Haze A R² S/T | Haze β R² S/T |",
              "|---|---:|---:|---:|---:|---:|"]
    for s in STAGES:
        p=r["probes"][s];q=r["probes"][SITES[s]]
        lines.append(f"| {s} | {p['task']['accuracy']:.2f}/{q['task']['accuracy']:.2f} | {p['sigma']['accuracy']:.2f}/{q['sigma']['accuracy']:.2f} | {p['rain_fraction']['r2']:.2f}/{q['rain_fraction']['r2']:.2f} | {p['airlight']['r2']:.2f}/{q['airlight']['r2']:.2f} | {p['beta']['r2']:.2f}/{q['beta']['r2']:.2f} |")
    lines += ["","| Student | Rain fraction R² enc3 / dec1 / dec3 | Task accuracy enc0 / dec3 | σ accuracy enc0 / dec3 |",
              "|---|---:|---:|---:|"]
    for name in ("S48","S47","S11","S54"):
        p=reps[name]["probes"]
        lines.append(f"| {name} | "+" / ".join(f"{p[s]['rain_fraction']['r2']:.2f}" for s in ("enc3","dec1","dec3"))+" | "+" / ".join(f"{p[s]['task']['accuracy']:.2f}" for s in ("enc0","dec3"))+" | "+" / ".join(f"{p[s]['sigma']['accuracy']:.2f}" for s in ("enc0","dec3"))+" |")
    lines += ["","![S48 stage probes](probes_S48.png)"]
    lines += ["","## A5. Teacher frequency-module self-dependence","",
              "Existing `reports/dehaze_dataset_comparison.md` shows the released frequency mask is empty. That does not make the whole trained `FreModule` an identity. The following one-at-a-time frozen-checkpoint bypasses compare with the same full Rain100L, BSD68 σ25 and 91 clear-GT SOTS baselines. `FreRefine` is replaced with low+high; full `fre*` modules pass through the decoder feature.","",
              "| Bypassed module | Rain ΔPSNR | σ25 ΔPSNR | Haze ΔPSNR |",
              "|---|---:|---:|---:|"]
    for key,v in ablate["ablations"].items():
        vals=[v["tasks"][t]["dpsnr"] for t in ("derain","denoise25","dehaze")]
        lines.append(f"| {key} | "+" | ".join(f"{x:+.3f}" for x in vals)+" |")
    if scaled:
        lines += ["","The `fre*` learned bypass scale (`para2`) averages 0.009–0.030, so replacing a module with unscaled `y` is a severe scale shift. A second ablation removes only its `out × para1` branch and retains `y × para2`:","",
                  "| Scale-preserving bypass | Rain ΔPSNR | σ15 ΔPSNR | σ25 ΔPSNR | σ50 ΔPSNR | Haze ΔPSNR |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key,v in scaled["modules"].items():
            vals=[v["tasks"][t]["dpsnr"] for t in ("derain","denoise15","denoise25","denoise50","dehaze")]
            lines.append(f"| {key}: omit out × para1 | "+" | ".join(f"{x:+.3f}" for x in vals)+" |")
    lines += ["","A whole-module bypass changes both learned feature transforms and feature scale. Its large loss establishes dependence on that path but does not isolate FFT masking. The scale-preserving result isolates the learned auxiliary path more closely. The near-zero `FreRefine` effects are consistent with the prior empty-mask finding.","",
              "## B. Frozen-S48 teacher-feature injection","",
              "For each site, a zero-initialised 1×1 adapter alone was trained for 1,500 steps with AdamW 1e-3, batch 8 of 128-pixel real-mixture crops and Charbonnier loss. The map is enc0←encoder_level1, enc1←encoder_level2, enc2←encoder_level3, enc3←latent, middle←pool2(latent), dec0←pool2(decoder_level3), dec1←pool2(decoder_level2), dec2←pool2(decoder_level1), dec3←refinement; spatial resizing handles other shape differences. Its control has identical parameters and data, but receives teacher features rolled to a different image. At evaluation, the control receives the next image's feature, resized to the target shape. All S48 weights remain frozen. Gain is measured relative to the same baseline; the final column subtracts the control gain.","",
              "| Site | Teacher map | Rain matched/control/net | σ25 matched/control/net | Haze matched/control/net |",
              "|---|---|---:|---:|---:|"]
    for s in ORDER:
        if s not in inj:
            lines.append(f"| {s} | {MAP[s]} | pending | pending | pending |")
            continue
        e=inj[s]["evaluation"]
        fmt=lambda t:f"{e[t]['matched_gain']:+.3f}/{e[t]['control_gain']:+.3f}/{e[t]['control_subtracted_gain']:+.3f}"
        lines.append(f"| {s} | {MAP[s]} | {fmt('derain')} | {fmt('denoise25')} | {fmt('dehaze')} |")
    lines += ["","All three BSD68 noise levels were evaluated. Matched/control/net gains for the two additional levels:","",
              "| Site | σ15 | σ50 |","|---|---:|---:|"]
    for s in ORDER:
        if s not in inj:
            lines.append(f"| {s} | pending | pending |")
            continue
        e=inj[s]["evaluation"]
        fmt=lambda t:f"{e[t]['matched_gain']:+.3f}/{e[t]['control_gain']:+.3f}/{e[t]['control_subtracted_gain']:+.3f}"
        lines.append(f"| {s} | {fmt('denoise15')} | {fmt('denoise50')} |")
    lines += ["","![Injection gains across tasks](injection_gain.png)","",
              "![Rain100L injection gains](injection_rain.png)"]
    lines += ["","### Where to focus","",
              "**Measurement.** Rain is the main actionable teacher gap: S48 trails by 1.507 dB (paired-image 95% CI −1.750 to −1.203) and 66.9% of its net extra error energy lies in the middle radial band. Its remaining rain error is concentrated on the streak mask. At σ25 it trails by 0.305 dB; 50.0% of its net extra error is high-frequency. S54 narrows the provisional clear-GT haze gap to 0.140 dB, while `TRACE_AND_PLAN_2026-10-04.md` F11 shows the teacher shares the real-haze failure. Synthetic haze should not drive the architecture ranking.",""]
    practical=[s for s in inj if inj[s]["evaluation"]["derain"]["matched_gain"]>0
               and inj[s]["evaluation"]["derain"]["control_subtracted_gain"]>0]
    practical.sort(key=lambda s:inj[s]["evaluation"]["derain"]["matched_gain"],reverse=True)
    latent=[s for s in inj if s not in practical and inj[s]["evaluation"]["derain"]["control_subtracted_gain"]>0]
    latent.sort(key=lambda s:inj[s]["evaluation"]["derain"]["control_subtracted_gain"],reverse=True)
    unsupported=[s for s in ORDER if s in inj and s not in practical and s not in latent]
    fmt=lambda s:f"{s} (absolute {inj[s]['evaluation']['derain']['matched_gain']:+.3f}, beyond control {inj[s]['evaluation']['derain']['control_subtracted_gain']:+.3f} dB)"
    lines.append("**Inference, ranked focus.** 1. Sites with both positive absolute rain gain and positive gain beyond control: " +
                 (", ".join(map(fmt,practical)) if practical else "none") +
                 ". 2. Sites with image-specific teacher signal but no absolute rain gain: " +
                 (", ".join(map(fmt,latent)) if latent else "none") +
                 ". 3. Unsupported by this adapter test: " +
                 (", ".join(map(fmt,unsupported)) if unsupported else "none") +
                 ". Preserve denoise and inspect rain streak regions in any follow-up. Adapter gains show what a frozen student can use from teacher features, not what a deployable student block will learn on its own.")
    lines += ["","**Limits.** Phase B is one 1,500-step run per site with no seed replication or per-image confidence interval. Sites draw successive, different batches from the same seeded balanced training stream; the matched and control arms within each site see identical batches. The adapters train on 128 crops and are evaluated on full images, so a negative absolute gain can reflect crop-to-full-image mismatch. The training roll can change task as well as image within a balanced batch; evaluation donors remain within the same task. Feature probes use only 40 images per task. The provisional haze subset still needs manual GT adjudication."]
    runtime=sum(v["runtime_s"] for v in reps.values())+sum(v["runtime_s"] for v in native.values())+sum(v["runtime_s"] for v in exact.values())+sum(load(f"gap_budget_{k}.json")["runtime_s"] for k in budget)+ablate["runtime_s"]+(scaled["runtime_s"] if scaled else 0)+sum(v["train_runtime_s"] for v in inj.values())
    runtime+=sum(v["runtime_s"] for gate in sanity.values() for v in gate["scores"].values())
    lines += ["",f"Measured compute/runtime across saved stages: {runtime/60:.1f} min (excludes report rendering and any interrupted warm-up).",""]
    path=figpath("AUDIT.md")
    path.write_text("\n".join(lines))
    print(path)


if __name__=="__main__":
    main()
