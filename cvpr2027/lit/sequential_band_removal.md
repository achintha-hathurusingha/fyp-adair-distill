# Sequential / progressive / cascaded degradation removal: does staging itself buy anything?

Written 2026-09-08, as a decision input for the band-sequential redesign of the frequency
block. Companion to `lit/frequency_blocks_review.md` (which asked whether *parallel* band
blocks work) and to `theory/band_decomposition.md` (which derived what a band bank costs and
why our bands were exchangeable). **The question here is narrow: is there evidence that
processing degradation frequency components ONE AT A TIME, each stage seeing the previous
stage's output, is better than doing them all at once -- separately from the fact that a
cascade is deeper?**

Every claim below carries a URL. Where a number could not be verified from the paper itself
it is marked as such. Numbers marked *(from PDF)* were read off the camera-ready.

---

## 0. TL;DR

1. **The staging question is almost never asked properly.** Across ~20 papers, "ablation on
   the number of stages" is nearly always a **depth ablation**: adding a stage adds a
   subnetwork. MPRNet, the most-cited multi-stage paper, goes 5.6M -> 11.3M -> 20.1M
   parameters as it goes 1 -> 2 -> 3 stages, then concludes that multi-stage design is
   validated. It is not.
2. **Four controlled experiments exist. Three of them say sequencing is worth little or
   nothing; one says it is worth a little.** The cleanest (MSSNet Table 3, parameter-matched
   to 0.2%) finds a 4-stage single-scale model and a 6-stage coarse-to-fine model **tie to
   0.01 dB**. The authors concede parity and rebrand it as a compute win.
3. **What does carry weight is not the sequencing but what flows between stages.** RESCAN:
   staging *without* a cross-stage state is **worse** than one shot. PReNet: at matched
   parameters, adding a cross-stage recurrent state is worth **+0.91 dB**. DGUNet: holding
   the 7-stage depth fixed and deleting only the between-stage physics step costs
   **0.55 dB**. The stages are a scaffold; the inter-stage operator is the mechanism.
4. **Nobody ablates the ORDER.** Not one paper in this review reverses coarse-to-fine, or
   runs high-band-first against low-band-first, as a controlled variable. This is a genuine
   gap and it is directly ours to fill.
5. **The one thing the literature does agree on is the direction we measured.** Every
   frequency-progressive design that exists -- ERR, AFENet, UHD-Processer, PSR-SRN -- goes
   **low frequency first**, and the F-Principle says networks fit low frequencies first
   anyway. Our derain band decomposition (75% of the gap in the two lowest bands) points the
   same way. Agreement, but weak agreement: none of them tested the reverse.
6. **Seed variance: still essentially zero.** One paper in this entire review reports a mean
   over repeats, and only for a side experiment. Several headline results (0.01 dB,
   0.02 dB, 0.11 dB, 0.18 dB) sit inside our own reproducibility floors.

---

## 1. Progressive and recurrent deraining

### 1.1 RESCAN (ECCV 2018) -- the result that should have ended the debate

[paper](https://arxiv.org/abs/1807.05698) / [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.05698)

**What is staged.** Not scale and not frequency: **rain layers**. The model is
`O = B + sum_i R^i` (Eq. 2), extended with atmospheric light in Eq. 3, and stage *s*
estimates one streak population `R_s`, then `O_{s+1} = O_s - R_s`. The grouping is by
"similar shape or depth", i.e. geometry, not band.

**The ablation that matters.** Table 4 varies only the inter-stage connection at fixed
architecture. `Iter` is defined verbatim as *"the framework that leaves out states of
previous stages"* -- i.e. the same blocks, run in sequence, with no information carried:

| variant | Rain800 PSNR | Rain100H PSNR |
|---|---:|---:|
| SCAN (single pass, no staging) | 23.45 | 23.56 |
| **Iter+Add (staged, no cross-stage state)** | **23.36** | **22.81** |
| ConvRNN+Add | 24.09 | 23.34 |
| ConvGRU+Full | 24.18 | **26.45** |
| ConvLSTM+Full | **24.37** | 25.64 |

**Staging on its own is worse than one shot on both datasets** (-0.09 and -0.75 dB). Every
gain in the table comes from adding a recurrent state between stages, not from the fact of
sequencing. This is the single most decision-relevant number in the deraining literature for
us, and it is almost never quoted.

Caveats: the paper does not state the stage count for each row, nor parameter counts, so
Iter+Add is depth-matched to the recurrent rows but *deeper* than SCAN. That makes the
result stronger, not weaker -- the deeper staged model loses to the shallower single pass.
Order: no claim that early stages handle different frequencies than late ones. Weight
sharing: shared (it is an RNN), never ablated. Seed variance: none.

### 1.2 PReNet (CVPR 2019) -- a nearly parameter-matched test of cross-stage state

[paper](https://arxiv.org/abs/1901.09221) / [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.09221)

**What is staged.** Repeated refinement at **full resolution**. No downsampling, no bands.
`x^{t-0.5} = f_in(x^{t-1}, y)`, `x^t = f_out(f_res(x^{t-0.5}))`, weights shared across all T
stages.

**The useful pairing.** From the paper's ablation table:

| model | PSNR | SSIM | params |
|---|---:|---:|---:|
| PRN (progressive, **no** recurrent state) | 28.07 | 0.884 | **95,107** |
| PReNet_r (progressive **+** LSTM state, intra-stage recursion) | **28.98** | 0.892 | **94,979** |
| PRN_r | 27.43 | 0.874 | 21,123 |
| PReNet | 29.46 | 0.899 | 168,963 |

PRN and PReNet_r are matched to **128 parameters out of 95,000** and differ in whether a
state is carried across stages. **+0.91 dB for the cross-stage state.** Same conclusion as
RESCAN, from an independent architecture: the scaffold is free, the information flow is what
you pay for and what you get.

Two more relevant rows. Stage count T=2..7 gives 27.27 / 28.01 / 28.60 / 28.92 / **29.32** /
29.24 -- monotone then *down* at T=7, with parameters **constant** because weights are
shared. So this is a pure sequential-depth curve at fixed capacity, and it saturates and
reverses by stage 7. And `PReNet_x`, which drops the re-injection of the original rainy
image `y` at each stage, loses 0.55 dB (28.91 vs 29.46): **each stage must keep seeing the
original degraded input, not only the previous stage's output.** That is a concrete design
constraint for a band cascade.

No frequency claim anywhere in PReNet. No order ablation. No seed variance.

### 1.3 MPRNet (CVPR 2021) -- the citation everyone uses, and why it does not support the claim

[paper (from PDF)](https://openaccess.thecvf.com/content/CVPR2021/papers/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.pdf)

**What is staged.** Repeated refinement plus a *patch* schedule -- stages 1-2 are
encoder-decoders on 4 then 2 patches, stage 3 (ORSNet) never downsamples. It is not a
resolution pyramid and there is **no frequency decomposition anywhere in the paper.**

Table 6 (GoPro): 1 stage U-Net 28.94, 1 stage ORSNet 28.91, 2 stages 29.40/29.53/29.70,
3 stages 29.86, +CSFF 30.07, +SAM 30.31, both 30.49. Table 7 gives the parameter counts the
ablation omits: **5.6M -> 11.3M -> 20.1M** for 1 -> 2 -> 3 stages, PSNR 30.43 -> 31.81 ->
32.66. The paper's inference -- *"our model yields better performance as the number of stages
increases, which validates the effectiveness of our multi-stage design"* -- does not follow.
Capacity, depth and stage count move together.

Distinct (unshared) stages, never ablated. No order experiment. No seed variance. Note the
CSFF ablation is 0.18 dB, inside our derain floor at every window.

### 1.4 Adaptive Frequency Enhancement Network (AFENet) -- explicit low-to-high, weakly tested

[arXiv 2407.14292](https://arxiv.org/abs/2407.14292) / [HTML](https://arxiv.org/html/2407.14292v1)

The closest published thing to our proposal in the deraining line. Bands are produced in one
shot by a decomposition module, but the *enhancement* is sequential and ordered: verbatim,
*"we facilitate interaction between different frequency components, progressively leveraging
the enhanced lower-frequency representations to enhance the higher-frequency components."*
**Low band first, explicitly.**

Ablation (Table IV, RainDS): full 33.27; without decomposition 32.48; DCT instead of learned
decomposition 32.04; **no interaction between frequency branches 32.98 (-0.29 dB)**;
concatenation instead of aggregation 32.44.

The `no interaction` row is a genuine parallel-vs-sequential comparison with the same modules
and the same bands -- **and it is worth only 0.29 dB**, less than the 0.79 dB from having a
decomposition at all and less than the 0.83 dB from the aggregation module. The order is
asserted, never reversed. Uses MDTA attention with softmax (not exportable for us). No seed
variance.

Their motivating measurement is useful to us independently: a DCT analysis over 1000+ rainy
pairs finds **rain streaks concentrated in high frequencies but rain accumulation and
raindrops in mid and low frequencies**. Only shown as figures, no tabulated numbers.


---

## 2. Deep unfolding: sequential by construction, and honest about why

Unfolding is the one family where the cascade is not a design choice but a translation of an
iterative solver. That makes it the right place to ask what the staging buys, because the
between-stage operator is explicit.

### 2.1 What the family's own survey claims, and what it shows

[Monga, Li & Eldar, *Algorithm Unrolling*, IEEE SPM 2021](https://arxiv.org/pdf/1912.10557)

The definitional structure, verbatim: *"Many traditional iterative algorithms have a fixed
pattern in their iteration steps: a linear mapping followed by a non-linear operation."*
This is exactly our own constraint restated -- **a cascade of linear filters is one linear
filter, so the entire content of an unrolled cascade is the nonlinearity between stages.**
The survey treats that alternation as the invariant of the whole family.

The parameter-efficiency claim -- *"the unrolled networks are highly parameter efficient and
require less training data ... they tend to generalize better than generic networks"* -- is
supported by **Table II, which reports runtime and parameter count with no accuracy column**,
comparing numbers self-reported by different papers on different pipelines. There is no
matched-accuracy control anywhere in the survey. The survey also concedes, without
experiment, that unrolled nets *"have lesser representation power than generic neural
networks."* If we need a citable statement that the field's central efficiency claim rests on
uncontrolled cross-paper comparison, that table is it.

### 2.2 ISTA-Net / ISTA-Net+ (CVPR 2018)

[arXiv 1706.07929](https://arxiv.org/pdf/1706.07929) /
[code](https://github.com/jianzhangcs/ISTA-Net-PyTorch)

Staged: repeated refinement of one variable at one scale, `Np` phases each equal to one ISTA
iteration. Phase-count evidence is Figure 4, a curve with no tabulated dB -- a depth
ablation -- and there is **no matched-parameter one-shot control in the paper.**

What it does have is Table 4, at fixed depth Np=9, varying only sharing (Set11, 25% CS):
all-shared 31.53 (37,442 params); shared step+transform 32.28; shared threshold+transform
32.08; shared transform only **32.36 (37,458 params)**; fully unshared **32.57
(336,978 params)**. A **9x parameter increase buys 0.21 dB**, while **18 extra per-stage
scalars buy 0.83 dB**. Per-stage step sizes and thresholds -- not per-stage convolutions --
carry the benefit of unsharing. For a cheap mobile cascade that is a very attractive
finding: *stage-specific scalars, shared stage weights.*

Nonlinearity: Figure 6 ablates ReLU at matched depth and credits it explicitly -- *"the
nonlinearity plays an important role in facilitating satisfaction of the symmetry
constraint, improving network stability, and learning a suitable transform."* **No dB number
is given; do not cite one.**

Frequency: none, beyond an asserted line that the residual carries *"some missing
high-frequency component"*, never ablated. No order ablation. No seed variance.

**Export.** The only member of this family that ports cleanly. Soft-threshold
`sign(x)*relu(|x|-t)` is algebraically `Relu(x-t) - Relu(-x-t)`: Relu/Sub/Add only. The data
step is a MatMul against a **constant** matrix -- a Gemm foldable to a 1x1 Conv, not
attention. The CS-MRI variant sets the sensing matrix to a DFT and is not exportable.

### 2.3 USRNet (CVPR 2020) and ADMM-CSNet -- correct, sequential, and unshippable

[USRNet arXiv 2003.10428](https://arxiv.org/pdf/2003.10428) /
[ADMM-Net arXiv 1705.06869](https://arxiv.org/pdf/1705.06869)

USRNet alternates a data module (closed-form deconvolution) with a shared ResUNet prior,
K=8. Note the scale handling is **inside** a stage (the prior is a 4-scale U-Net), not across
stages -- the staging axis is the solver, not resolution. The only iteration evidence is one
sentence: K=5 instead of K=8 costs *"about 0.1dB on Gaussian blur kernels and 0.3dB on motion
blur kernels"* -- confounded, and there is no one-shot control. Weight sharing is used and
never quantified.

There is one observational ordering claim worth recording, because it is the closest the
unfolding line comes to our hypothesis: from Figure 5, *"P can also act as a detail enhancer
for high-frequency recovery"*, with early iterations doing structure and *"last few
iterations"* recovering *"tiny structures and fine textures"*, and Figure 6(b) showing the
learned noise level *"has a decreasing tendency with the number of iterations"*. **That is a
learned low-to-high schedule, observed post hoc, with no ablation and no metric.**

ADMM-Net contributes the one approximately parameter-matched staging control in the family.
Table 5 (brain, 20% sampling): Ns=3/Nt=1 37.90; Ns=3/Nt=2 38.03; Ns=3/Nt=3 38.08;
**Ns=4/Nt=1 38.21**, with the verbatim conclusion *"adding more stages is more effective than
adding more iterations in the sub-stages."* **The staged structure beats raw inner depth by
0.18 dB.** At our floors a single draw that size proves nothing, and the paper calls it
"significantly higher" with no statistical basis. For contrast, in the same paper widening
the filter from 3x3 to 5x5 buys 0.57 dB.

**Export: both fail, irreducibly.** USRNet's data step needs `rfft`/`irfft`, complex
conjugation and complex division in **every** one of 8 iterations, and the closed form exists
only in the Fourier domain; ADMM-Net's per-stage reconstruction layer needs FFT plus a
complex diagonal inverse. This is the pattern that matters for us: **the unfolding designs
that keep the analytic physics step buy interpretability with an FFT, and the FFT is what
kills mobile export.** The two that survive (ISTA-Net, DGUNet) are exactly the two that
*learn* the forward operator as convolutions instead. Our own export audit found the same
failure family from the other direction -- four of ten recent all-in-one methods fail on
`aten::fft_rfft2` or value-dependent indexing (`evidence/export_audit_ten.md`).

### 2.4 RCDNet (CVPR 2020) -- unfolding for rain, depth ablation only

[arXiv 2005.01333](https://arxiv.org/pdf/2005.01333)

17 stages alternating a rain-map net and a background net. Table 1 stage sweep (Rain100L):
S=0 35.93, S=2 38.46, S=5 39.35, S=8 39.60, S=11 39.81, S=14 39.90, **S=17 40.00**, S=20
39.91. S=0 is *"the initialization ... directly regarded as the recovery result"* -- a single
convolution. Treating that as the one-shot baseline is invalid; the 2.53 dB from S=0 to S=2
is capacity. The loss is applied at **every** stage, so the stage-count gain is partly deep
supervision. No sharing comparison, no frequency staging, no seeds. Exportable in principle
(no FFT, no attention) but 17 full-resolution stages is the real obstacle, and
`ConvTranspose` would need re-expressing as Resize+Conv or DepthToSpace.

### 2.5 DGUNet (CVPR 2022) -- the ablation template we should copy

[arXiv 2204.13348](https://arxiv.org/pdf/2204.13348)

7 stages, each a learned gradient-descent module (FGDM) plus a multi-scale proximal U-Net.
The key experiment, verbatim: *"we remove the Flexible Gradient Descent Module (FGDM) from
our DGUNet+, leading to an UNet-cascading structure ... there are 0.55 dB degradations on the
Rain100H."*

| Rain100H | DGUNet+ | w/o FGDM | w/o SP | w/o ISFF |
|---|---:|---:|---:|---:|
| PSNR | **31.06** | 30.51 | 30.92 | 30.09 |

**This is depth-matched**: same 7 stages, same proximal U-Nets, only the between-stage
operator deleted. Put it beside the paper's own depth sweep in Table 5 (3 / 5 / 7 / 9 stages
= 29.67 / 30.43 / 31.06 / 31.27):

- **depth, 3 to 9 stages: +1.60 dB**
- **the sequencing mechanism, at fixed depth: +0.55 dB**

Same paper, same test set. That ratio is the honest picture of what staging buys. Note the
control is slightly *smaller* than the full model (deleting FGDM deletes its weights), which
biases in favour of the claim.

DGUNet vs DGUNet+ is also a shared/unshared pair at matched depth: shared average 33.06 vs
unshared 33.46 across five rain sets (+0.40 dB), **but it loses 0.15 dB on Test1200** -- near
the noise floor on at least one set, from single runs. Parameter counts for the pair could
not be verified.

No frequency staging, no order ablation, no seed variance. Exportable in principle -- FGDM
learns the operator rather than solving it, so no FFT; MaxPool/Resize/Conv/Sigmoid/
GlobalAveragePool only -- but 7 stages times a 3-scale U-Net is expensive. Paper-level read,
not a verified export.

### 2.6 The pre-deep cascades: TNRD (and CSF)

[TNRD, arXiv 1508.02848](https://arxiv.org/abs/1508.02848) /
[CSF, CVPR 2014](https://openaccess.thecvf.com/content_cvpr_2014/html/Schmidt_Shrinkage_Fields_for_2014_CVPR_paper.html)

TNRD is the purest instance of "linear filter bank, nonlinear shrinkage, repeat", with
**distinct filters and distinct influence functions per stage**. Stage sweep: TNRD 5x5 at
T=2/5/8 = 28.58 / 28.78 / 28.83; TNRD 7x7 = 28.77 / 28.92 / 28.95; *"the performance of the
TNRD 5x5 model saturates after stage 5."* Joint over greedy training is *"about 0.1dB ... for
the cases of T>=5"*. Fixed influence functions with shared filters 28.60 vs trainable
influence functions with distinct filters 28.86, and the paper's own verdict: *"the most
critical factor of our proposed training model lies in the adjustable influence functions"*
-- **the nonlinearity, not the cascade.** Filters are described as derivative-like at various
orders and orientations; there is **no per-stage frequency analysis**, so TNRD supports no
band-ordering claim either way.

TNRD is also the only paper in this review that says anything about initialisation
sensitivity: *"it is not very sensitive to initialization"*, with a **+/-0.01 dB** spread
across random inits under greedy training. Read that as a statement about that setting
(small model, small data, per-stage greedy fitting), not as reassurance about ours -- and
note that greedy per-stage training is precisely the regime where a cascade cannot drift into
an arbitrary role assignment, which is the failure mode we are trying to fix.

CSF details could not be verified: the author's PDF host presents a self-signed certificate
and the CVPR open-access mirror returns 403 to us. **Do not cite CSF numbers from this note.**

---

## 3. Coarse-to-fine and multi-scale progressive restoration

**Read this section with one distinction in hand: none of these papers stage over frequency
band.** They stage over resolution, over patches, or over nothing at all (plain refinement).
Downsampling is a lowpass followed by decimation, so scale-staging is a *lossy, aliased,
non-invertible* approximation to band-staging. Papers in this line routinely describe their
coarse stage as handling "structure" and their fine stage as handling "detail", which reads
as a frequency claim and is not one.

### 3.1 MSSNet (ECCVW 2022) -- the paper that actually ran the experiment

[arXiv 2202.09652](https://arxiv.org/pdf/2202.09652), Kim, Lee & Cho

MSSNet is the only paper found that separates *scale* from *stage* as independent axes and
then controls capacity. It contains two experiments we cannot get anywhere else.

**Table 3 -- parameter-matched single-scale vs coarse-to-fine.**

| | MSSNet-Single (4 stages, one scale) | MSSNet-Multi-Small (6 stages, 3 scales) | MSSNet-Multi |
|---|---:|---:|---:|
| final PSNR | **31.59** | **31.58** | 31.75 |
| params (M) | 4.39 | **4.38** | 6.61 |
| MACs (G) | 660.69 | **574.82** | 621.60 |

Parameters matched to 0.2%. **The coarse-to-fine cascade ties the single-scale model to
0.01 dB.** It is 13% cheaper in MACs. The authors' own gloss, verbatim: *"although
MSSNet-Multi-Small has a similar number of parameters and a much smaller computation cost, it
still achieves a similar PSNR for the final result to that of MSSNet-Single. This proves the
advantage of the coarse-to-fine approach against the single-scale approach."* They concede
accuracy parity and rebrand it as an efficiency result. MSSNet-Multi does reach 31.75, at 51%
more parameters -- capacity, not sequencing.

**Table 5 -- identical capacity AND identical FLOPs, different stage allocation.** Weights are
shared across stages, so stages can be moved between scales at constant cost:

| | S1 | S2 | S3 | PSNR | params (M) | MACs (G) |
|---|---:|---:|---:|---:|---:|---:|
| M123 | 1 | 2 | 3 | **29.58** | 1.18 | 521.33 |
| M552 | 5 | 5 | 2 | 29.27 | 1.18 | 521.33 |

**0.31 dB from *where* the stages sit, at exactly matched params and MACs.** This is the
cleanest sequencing-adjacent number in the whole literature. Replicated on a DeepDeblur
backbone in Table 4 (D246 27.38 vs D444L 27.26 at 27% fewer parameters).

Taken together the two tables say something precise and useful: **whether you stage at all is
worth ~0.01 dB; how you allocate a fixed budget across the staging axis is worth ~0.31 dB.
Sequencing is a resource-allocation knob, not a source of representational power.**

Two further MSSNet points bear directly on us. First, their criticism of coarse-to-fine,
verbatim: *"downsampling causes significant information loss ... large receptive fields are
still required for finer scales ... Restoring detail at one pixel inevitably needs to
aggregate information spread over an area of the blur size regardless of a result from the
previous scale."* Transposed to frequency: **staging over bands does not relieve the
high-band stage of needing low-band context** -- which is an argument for feeding every stage
the original input, exactly as PReNet found empirically (1.2).

Second, they replace bilinear downsampling with **pixel-unshuffle**, a lossless invertible
split, and gain: no PUS/PS 31.54, +PUS 31.67, +PUS+PS 31.75 (from the arXiv HTML; not
verified against the camera-ready). That is the closest published thing to an invertible band
split in this family, and it costs no forbidden operator -- pixel-shuffle is `DepthToSpace`,
pixel-unshuffle is Reshape+Transpose+Reshape.

Weight sharing (arXiv appendix, **not verified against the PDF**): MSSNet-WS 31.83 dB /
2.85M vs MSSNet 33.01 / 15.59M -- sharing costs 1.18 dB for an 82% parameter cut. No order
reversal. **No seed variance**, and Table 5's 0.31 dB and Table 3's 0.01 dB are single runs.

### 3.2 MIMO-UNet (ICCV 2021) -- the anti-cascade argument

[from PDF](https://openaccess.thecvf.com/content/ICCV2021/papers/Cho_Rethinking_Coarse-To-Fine_Approach_in_Single_Image_Deblurring_ICCV_2021_paper.pdf)

The paper exists to argue that stacking sub-networks is not worth its cost: *"such efficiency
comes at the cost of the inevitable increase in the computational complexity and memory
usage, making the conventional methods difficult to be used for cost and time-sensitive
environments such as mobile devices."* Their answer is a **single** U-Net that takes
downsampled inputs and emits multi-scale outputs -- coarse-to-fine dissolved into deep
supervision inside one forward pass.

At **matched parameters** (6.8M each), MIMO-UNet 31.73 dB vs the 3-scale cascade SRN 30.26 dB
on GoPro, with measured runtime 0.008 s vs 0.342 s. And MIMO-UNet++ 32.68 vs 3-stage MPRNet
32.66, *"4.05 times faster."*

Component ablation (Table 4): multi-scale input + multi-scale output + asymmetric fusion
together buy **+0.30 dB** (31.16 -> 31.46) for +0.35M params; the largest single contribution
in the table is **the multi-scale frequency reconstruction loss, +0.27 dB** -- a loss, not an
architecture.

**The transferable trick:** that loss is an L1 penalty on the FFT of the outputs, and *"F
denotes the fast Fourier transform"* -- but it exists **only in training**. The exported graph
contains no FFT. We can get band-targeted supervision at zero inference cost and zero
forbidden operators. Given that our derain gap is 20.1/55.1/15.5/7.9/1.3/0.1% across radial
bands, a band-weighted loss is the cheapest possible way to act on that measurement.

No order reversal, no matched-depth sequencing control, no seed variance -- and note their
headline win over MPRNet is **0.02 dB**.

### 3.3 SRN-DeblurNet (CVPR 2018) -- the best pro-staging evidence, with a caveat

[from PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Tao_Scale-Recurrent_Network_for_CVPR_2018_paper.pdf)

Table 1 (GoPro), with the paper's own definitions: *"Single-scale model SS uses the same
structure as our proposed one, except that only a single-scale image is taken as input at its
original resolution. Recurrent modules are replaced by one convolution layer to ensure the
same number of convolutional layers."*

| | SS (single scale) | SC (3 independent stages) | w/o R (3 shared scales) | RNN | SR-EDRB3 (ConvLSTM) |
|---|---:|---:|---:|---:|---:|
| params | 2.73M | 8.19M | 2.73M | 3.03M | 3.76M |
| PSNR | 28.40 | 29.05 | **29.26** | 29.35 | 29.98 |

- **SS 28.40 -> w/o R 29.26 = +0.86 dB at identical parameters and identical conv-layer
  count.** This is the strongest pro-staging number in the review. **Caveat: FLOPs are not
  matched** -- the staged model runs the network over a 1/4 + 1/2 + 1 pyramid, roughly 1.31x
  the compute, and has 3x the effective sequential depth.
- **SC 29.05 < w/o R 29.26 at 3x the parameters**: independent per-stage weights *lose* to
  shared weights. Verbatim: *"independent parameters for each scale are not necessary and may
  be even harmful."* Their explanation is optimisation, not representation -- shared weights
  act *"similar to using data multiple times ... which actually amounts to data augmentation
  regarding scales."*
- The recurrent state adds a further +0.72 dB (w/o R 29.26 -> ConvLSTM 29.98) -- the same
  pattern as RESCAN and PReNet, a third time.

Scale-count evidence is a figure only: *"The more complete model with 3 scales further
produces better results ... but the improvement is already minor."* No order reversal, no
seed variance. **Export:** everything but the ConvLSTM is fine; the ConvLSTM needs Tanh and a
cross-scale state carry -- i.e. the +0.72 dB part is exactly the part we cannot ship as
written.

### 3.4 DMPHN (CVPR 2019) -- an accidental order reversal that nobody framed as one

[ar5iv](https://ar5iv.labs.arxiv.org/html/1904.03468)

DMPHN stages over **patches at constant resolution**, not scale: *"as the inputs at different
levels have the same spatial resolution, we can apply residual-like learning."* Information
flows **fine-grid to whole-image** -- the reverse direction to Nah/SRN's coarse-to-fine -- and
it matches SRN's PSNR at a fraction of the cost: 30.25 dB / 7.23M / 1100 G MACs against SRN's
30.26 / 8.06M / 20134 G (measured at 1280x720 in MSSNet Table 1).

**Same accuracy, opposite information-flow direction, 18x fewer MACs.** No paper frames this
as evidence about ordering, but it is the only near-controlled evidence that the
coarse-to-fine *direction* is not the load-bearing part of coarse-to-fine.

Stack-depth ablation (2/3/4 stacks = 30.71 / 31.16 / 31.20) scales parameters linearly --
uncontrolled, and saturating. Weight sharing costs 0.65 dB for a 3x parameter cut, the
opposite sign to SRN. No seed variance. Fully exportable (Conv/ReLU/Add/Concat plus static
patch splitting).

### 3.5 NAFNet, HINet, Restormer -- single-stage models beating multi-stage ones

[NAFNet ar5iv](https://ar5iv.labs.arxiv.org/html/2204.04676) /
[HINet](https://ar5iv.labs.arxiv.org/html/2105.06086) /
[Restormer](https://ar5iv.labs.arxiv.org/html/2111.09881)

NAFNet states the position outright: *"this paper adopts the single-stage UNet as
architecture"*, and then beats 3-stage MPRNet by **0.38 dB on GoPro at 8.4% of its MACs**
(33.69 vs 33.31, 65 G vs 778.2 G) and by 0.59 dB on SIDD at 1/9 the MACs. Restormer, also
single-stage, beats MPRNet on both tasks. Neither is a controlled sequencing ablation -- the
block designs differ -- but two independent single-stage architectures dominating the
canonical multi-stage model on cost *and* accuracy is the strongest circumstantial case
against staging-for-its-own-sake.

NAFNet's own ablation is the counterweight to any architectural story: **LayerNorm alone is
worth +3.39 dB on GoPro** (PlainNet 28.51 -> 31.90). Training stability, not topology, is the
dominant term. NAFNet is also the only paper in this review that repeats runs at all --
*"We report the mean of three experimental results"* -- and only for its application
experiments, not its ablations.

**Export, corrected against our own measurements.** A paper-level reading flags NAFNet's
LayerNorm (needs Sqrt/Div) and HINet's half-instance-norm as blockers. **Our export audit
contradicts that**: `evidence/export_audit_ten.md` records NAFNet exporting and profiling at
**6.110 ms, 100% NPU**, alongside Restormer at 564.493 ms / 100% NPU. So normalisation layers
are not in practice a blocker on our target, and the conservative allow-list understates what
the toolchain accepts. What *does* block, in our own measurements, is exactly what blocks in
this literature: `aten::fft_rfft2` (AdaIR, MoCE-IR, StarIR), value-dependent slicing and
tensor-indexed routers (AdaIR, MoCE-IR), and deformable convolution (AirNet). **Deraining and
deblurring cascades made of Conv/Add/Mul/Resize/Concat/Sigmoid export; anything that reaches
for the Fourier domain at inference does not.**

### 3.6 DeepRFT -- frequency, but parallel, and misused as precedent

[ar5iv](https://ar5iv.labs.arxiv.org/html/2111.11745)

The Res-FFT-ReLU block is a **two-branch residual**: a normal spatial ResBlock plus a
one-shot global FFT branch, summed. There is **no band splitting and no staging over
frequency** -- the nonlinearity is applied across the entire spectrum at once. Functionally it
is a global-receptive-field module wearing frequency clothing. **Anyone citing DeepRFT as
precedent for band-sequential processing is misciting it**, and its FFT is an irreducible
export failure for us.

---

## 4. Laplacian and wavelet pyramid cascades

### 4.1 LapSRN / MS-LapSRN -- the one depth-matched cascade-vs-one-shot test

[LapSRN, CVPR 2017, arXiv 1704.03915](https://arxiv.org/abs/1704.03915) /
[MS-LapSRN, TPAMI 2019, arXiv 1710.01992](https://arxiv.org/abs/1710.01992)

**What is staged.** The paper says "sub-band residuals"; what it implements is **scale**. Each
level upsamples x2 and predicts a residual image. The "band" is whatever an octave of a
Laplacian pyramid contains -- there is no DWT, no DCT, no designed filter.

**The ablation.** Table 2 (4x SR): no pyramid 30.58/27.61 (Set5/Set14) vs full 31.28/28.04 --
**+0.70 / +0.43 dB**. Whether this is depth-matched depends on which version you read:

- the **CVPR** version says *"we train a network with 10 convolutional layers"* while LapSRN
  at 4x uses d=10 layers **per level** over 2 levels, i.e. 20 -- **not matched**;
- the **journal** version fixes it: *"we train a LapSRN model with 5 convolutional layers ...
  at each pyramid level"* and *"we train this network using 10 convolutional layers in order
  to have the same depth as our LapSRN."*

**Cite the journal, never the CVPR version, for this number.** Even then parameters are not
reported and FLOPs are not matched (the pyramid does part of its work at lower resolution).
It remains the only depth-matched pyramid-cascade-vs-one-shot comparison found in this
cluster, and it favours the cascade -- **but it is a comparison over scale, not over band.**

**Weight sharing -- the most transferable result in this section.** MS-LapSRN Table 3 (4x):

| model | params | BSDS100 | Urban100 |
|---|---:|---:|---:|
| LapSRN (distinct weights per level) | 812k | 27.32 | 25.21 |
| **shared across pyramid levels** | **407k** | **27.32** | **25.20** |
| + recursion within level (D5R2) | 222k | 27.30 | 25.16 |
| D2R5 | 112k | 27.26 | 25.10 |

*"LapSRN_NS-D10R1 achieves comparable performance with the LapSRN while using only half of the
network parameters."* **Tying weights across pyramid levels is free: half the parameters for
0.01 dB.** Table 5 then shows the recovered budget is better spent on depth via recursion
(D5R8 at 222k / depth 84 = 25.38 Urban100, beating D10R4 at 407k). For a mobile band cascade
this is the single most useful number in the section: **share the stages, buy depth with
recursion, spend the savings elsewhere.**

Order: coarse-to-fine, asserted, **never ablated** in either version. No seed variance; the
paper reads meaning into 0.09 dB steps in its depth study. Export: green, with
`ConvTranspose` replaced by Conv+DepthToSpace or Resize+Conv.

### 4.2 MWCNN -- and the result that is a pre-written rejection of a naive band cascade

[CVPRW 2018, arXiv 1805.07071](https://arxiv.org/abs/1805.07071) /
[journal, arXiv 1907.03128](https://arxiv.org/abs/1907.03128)

**MWCNN is not a band cascade.** It is a U-Net in which max-pooling is replaced by Haar DWT
and up-convolution by IWT, and the four subbands are **concatenated as channels and fed
jointly** to the next block. The argument is receptive field without information loss, not
frequency scheduling. What is staged is resolution.

**Its depth-matched control is exactly the one this literature usually lacks**, and it is worth
having because it prices *invertible* downsampling against learned lossy downsampling (journal
Table V, sigma=50 denoise / Q=10 deblocking):

| | Set12 | Set68 | Urban100 | Classic5 | LIVE1 |
|---|---:|---:|---:|---:|---:|
| U-Net | 27.42 | 26.30 | 26.68 | 29.61 | 29.36 |
| U-Net+D (learnable stride-2 downsampling) | 27.46 | 26.21 | 26.99 | 29.68 | 29.43 |
| **MWCNN (Haar)** | **27.79** | **26.58** | **27.53** | **30.03** | **29.70** |

Same architecture, same depth, only the down/up operator changed: **+0.33 to +0.54 dB over a
*learnable* downsampler**, attributed to invertibility -- *"learning alone is not enough and
the violation of the invertibility can cause information loss."* Parameters are not reported
but are near-identical by construction (Haar is fixed-weight).

**The result we must design around.** Journal Table VI compares against Deep Convolutional
Framelets, which runs **a separate CNN per subband**:

| | Set12 | Set68 | Urban100 |
|---|---:|---:|---:|
| DCF (independent per-subband CNNs) | 27.38 | 26.30 | 26.65 |
| DCF+R (per-subband **+ residual links**) | 27.61 | 26.43 | 27.18 |
| **MWCNN (all subbands jointly)** | **27.79** | **26.58** | **27.53** |

Verbatim: *"independent processing of subbands harms intra-frequency information dependency"*,
and from the conclusion, *"independent processing of subbands is not suitable for image
restoration ... By taking all subbands as input, MWCNN is more powerful in modeling inter-band
dependency."*

**This is the strongest published objection to band-separated design: 0.41 dB on Set12,
0.88 dB on Urban100.** It is not a refutation of *our* proposal -- a cascade conditions later
bands on earlier ones, so inter-band dependency survives in one direction, and DCF+R shows
that restoring even a residual link recovers most of the gap. But it is exactly what a
reviewer who knows this literature will raise. **Design consequence: every stage must see the
full running reconstruction, not only its own band.** That is the same constraint PReNet
measured (+0.55 dB for re-injecting the original input at every stage) and the same one
MSSNet argued for from receptive fields.

Table VII (wavelet levels 0..4: Set12 26.84 / 27.25 / 27.64 / 27.79 / 27.80) is **not**
depth-matched -- level 0 is a 6-layer CNN against level 3's 24 -- so it proves nothing about
wavelets. Note it saturates at 0.01 dB from level 3 to 4. No order, no sharing, no seeds; the
paper draws conclusions from 0.01 dB gaps.

**Export: green, and this is the cheapest legal band split we have.** Haar analysis is a
fixed-weight depthwise stride-2 convolution (`h0 = [1,1]/sqrt2`, `h1 = [-1,1]/sqrt2`, 2D
subband filters by outer product), equivalently SpaceToDepth (Reshape+Transpose) followed by a
fixed 4x4 mixing conv; synthesis is DepthToSpace plus the inverse mixing. All allowed ops.

### 4.3 PT-MWRN -- the closest published analogue, and its number is sobering

[arXiv 2010.12422](https://arxiv.org/abs/2010.12422)

Progressive *training* of a multi-level wavelet residual net: stage 1 trains the coarsest
scale against the clean image's wavelet subbands at that scale, stage 2 adds the next scale
and fine-tunes, stage 3 adds the finest. Coarse-to-fine, band-supervised, **same network and
same parameters throughout -- only the training procedure changes.** Table III, BSD68
sigma=25:

| | PSNR |
|---|---:|
| MWCNN baseline | 29.41 |
| MWRN (4 residual blocks) | 29.45 |
| MWRN + subband input + scale-specific loss | 29.48 |
| **PT-MWRN (progressive schedule)** | **29.51** |

**The progressive schedule buys +0.03 dB over the identical network trained jointly.** Single
run, no seeds.

**Calibrate on this.** Our denoise reproducibility floors are 0.121 / 0.116 / 0.066 dB by
window. **PT-MWRN's headline progressive gain is below all three.** Run on our infrastructure
with a second seed it would be indistinguishable from noise. Two consequences: (i) do not
treat this paper as prior evidence that progressive band training works; (ii) **do not
pre-register a sequencing bar anywhere near 0.03 dB.** Their own motivation is worth quoting
against them: *"quantitative gains by MWCNN variants with more decomposition levels and more
convolutional layers are very limited, at most 0.03 dB"* -- and their fix delivers the same
0.03 dB.

Order asserted (curriculum/initialisation), never reversed. Export: green, and the schedule is
training-only, so it costs nothing at inference.

### 4.4 The rest of the wavelet line: parallel, not sequential

- **DWSR** ([CVPRW 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Guo_Deep_Wavelet_Prediction_CVPR_2017_paper.html)):
  10 conv layers, 4 subbands in, 4 subband residuals out. **One shot, joint over bands.** Its
  comparison against VDSR is explicitly *not* depth-matched (10 layers vs 20), in the
  favourable direction for once. CVF returns 403 to us; details from the abstract page and
  the authors' repo, **ablations unverified**.
- **Wavelet-SRNet** ([ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Huang_Wavelet-SRNet_A_Wavelet-Based_ICCV_2017_paper.html)):
  parallel per-subband embedding branches predicted simultaneously. Its interesting knob is
  the **loss weighting across subbands** -- a texture loss exists precisely to stop the
  energetically dominant LL band from swamping the high-frequency subbands. That is the
  loss-side version of our problem. **Text not accessible (403); ablations unverified.**
- **Wave-Mamba** ([arXiv 2408.01276](https://arxiv.org/abs/2408.01276)) *is* low-band-first
  and conditional: LL is restored first, then the enhanced low-frequency feature corrects the
  high-frequency subbands. Table 3: high-frequency-only variants collapse to 10-12 dB;
  low-frequency block swapped for a parameter-matched residual block costs 1.28 dB; adding the
  LF->HF conditioning is worth +1.19 dB but **confounds conditioning with an extra block.** No
  reversed variant. Export: red (softmax attention, Top-1 value-dependent gather, selective
  scan). Domain is low-light UHD, where the degradation is low-frequency by construction, so
  treat as supporting rather than primary evidence.
- **SFNet / FSNet** (Cui et al.): **the brief's premise needs correcting.** Reading the
  released source ([SFNet](https://github.com/c-yn/SFNet), `models/layers.py`), the band split
  is `AdaptiveAvgPool2d` followed by `identity - low_part` -- **no FFT anywhere.** What blocks
  export is a softmax over the two-band attention vector (trivially replaceable) and
  `F.unfold` with value-dependent dynamic filters (not replaceable). Bands are parallel, not
  sequenced. "FSNet is FFT-based and therefore unportable" is a claim a reviewer could
  falsify; do not write it.

### 4.5 The one order ablation in the entire review

[WAVE, arXiv 2608.25302 (Aug 2026)](https://arxiv.org/abs/2608.25302) -- guided depth
super-resolution, four-level Haar, subbands consumed *"in reverse of their generation order,
i.e., coarsest first."* Table 5:

| | RMSE (TOFDSR, 16x) |
|---|---:|
| **WAVE (coarse-to-fine)** | **4.57** |
| WAVE-a (fine-to-coarse) | 4.79 |

*"significant increase in RMSE confirms that gains stem not merely from wavelet and semantic
hierarchies but from how both are consumed in a structure-first order."*

**This is the only published head-to-head low-first vs high-first number found, and it favours
low-first by about 4.6% relative.** Caveats: one dataset, one scale factor, one run, no seeds,
parameter counts not reported for the reordered variant, different task (guided depth SR), and
it was retrieved from a single source that we could not cross-check. **Verify before citing.**

---

## 5. Work that removes one frequency band at a time

This is the short section, because there is very little of it. Four designs, all of them
low-frequency-first, none of them with a depth-matched control, none with an order ablation.

### 5.1 ERR: zero-frequency -> low-frequency -> high-frequency (the closest prior art)

[arXiv 2503.13165, Mar 2025](https://arxiv.org/abs/2503.13165) (Zhao et al., *From Zero to
Detail: Deconstructing Ultra-High-Definition Image Restoration from a Progressive Spectral
Perspective*), extended as
[arXiv 2604.15654, Apr 2026](https://arxiv.org/abs/2604.15654) (*... with New Benchmark*).

**This is the only architecture found that stages explicitly over frequency band, sequentially,
with each stage taking the previous stage's output.** Three subnetworks -- zero-frequency
enhancer (DC, at H/8 x W/8), low-frequency restorer (at H/4 x W/4), high-frequency refiner (at
full resolution) -- chained by "progressive residual" connections. Note the scale/band
conflation is present here too: the bands are *implemented* at different resolutions.

Ablation (Table XVI of the extended version, UHD-LL):

| | A | B | C | D | E | F | **G (no progressive residual)** | **H (full)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSNR | 26.73 | 26.57 | 26.80 | 27.01 | 26.81 | 27.04 | **26.99** | **27.57** |

**Row G vs row H is the one frequency-band sequencing ablation in the literature**: identical
three-band decomposition, identical subnetworks, only the inter-stage progressive residual
removed. **0.58 dB.** It is the frequency-domain analogue of DGUNet's "w/o FGDM" (0.55 dB) and
of RESCAN's Iter-vs-recurrent gap, and it lands in the same place: **the bands are not the
mechanism, the link between them is.**

Table XX collapses stages instead: merged ZFE+LFR 26.97 (1.131M), ZFE only 27.15 (1.50M), LFR
only 27.06 (1.149M), full three-stage 27.57 (1.131M). Suggestive, but parameters are not
matched across rows and no one-shot parallel three-band baseline exists.

**Order.** Asserted, and defended only by a spectrum-exchange visualisation (Figure 4): *"the
trend without zero-frequency transformation ... exhibit[s] a suboptimal growth pattern, which
demonstrates the critical role of zero-frequency."* **There is no reversed-order experiment**
-- they never run high-frequency-first. Distinct (unshared) stages, no sharing ablation, no
seed variance.

**Export: no.** DCT plus KAN activations plus attention plus Mamba blocks. One useful
technical point though: **a fixed-size DCT is a constant real linear map, so it is a Conv with
frozen weights** -- unlike an FFT, DCT-style band splitting is NPU-legal in principle. The
same is true of a Haar lift.

### 5.2 UHD-Processer (CVPR 2025) -- low-to-high, but as a training curriculum

[CVPR 2025 open access](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_UHD-processer_Unified_UHD_Image_Restoration_with_Progressive_Frequency_Learning_and_CVPR_2025_paper.html)
/ [code](https://github.com/lyd-2022/UHD-processer)

*"A frequency domain decoupling progressive learning technique, motivated by curriculum
learning, to incrementally learn restoration mappings from low to high frequencies."* Read the
repo before citing this as architectural evidence: the README describes PFL as *"trains from
easy low-frequency components to harder high-frequency details"* and lists it as **"Stage 2:
unified restoration training (PFL)"** -- i.e. **a training schedule over a single network, not
a cascade of band stages.** We could not verify the architecture further; training code was
listed as not yet released. **Do not cite it as evidence that band-sequential *architecture*
works.** It is, however, direct evidence that low-to-high is the assumed direction, and it is
a cheap thing for us to try, since a curriculum costs nothing at inference.

### 5.3 PSR-SRN and progressive sub-band recovery

[IEEE Xplore 8859355](https://ieeexplore.ieee.org/document/8859355/) (Progressive Sub-Band
Residual-Learning Network for MR Image Super Resolution)

Recovers the i-th subband from the accumulated results of the previous i-1 subbands --
explicitly low-to-high, explicitly sequential. **Paywalled; we verified only the abstract and
secondary descriptions, and could not read its ablations.** Record it as existence proof of
the idea outside natural-image restoration, not as evidence.

### 5.4 The F-Principle: why low-to-high is the default answer

Get the citation right, because two groups found this three weeks apart and attributing it to
one is contestable:

- Xu, Zhang & Xiao, *Training Behavior of Deep Neural Network in Frequency Domain*,
  [arXiv 1807.01251](https://arxiv.org/abs/1807.01251) (Jul 2018), published
  [ICONIP 2019, LNCS pp. 264-274](https://link.springer.com/chapter/10.1007/978-3-030-36708-4_22)
  -- *"a DNN with common settings first quickly captures the dominant low-frequency
  components, and then relatively slowly captures the high-frequency ones"*; extended as
  [arXiv 1901.06523](https://arxiv.org/abs/1901.06523) (the "F-Principle" paper).
- Rahaman et al., *On the Spectral Bias of Neural Networks*,
  [ICML 2019 / arXiv 1806.08734](https://proceedings.mlr.press/v97/rahaman19a.html) --
  *"a learning bias of deep networks towards low frequency functions."*

Cite both; cite the arXiv year **and** the proceedings year.

Networks fit low frequencies first, then high. This matters twice for us. First, it is the
reason every frequency-progressive design in 5.1-5.3 goes low-to-high without feeling the need
to test it: **the order they impose is the order the optimiser would take anyway**, which
means a low-to-high curriculum may be buying much less than its authors think. Second, it
means the interesting experiment is the *reverse*: forcing high-band-first fights the implicit
bias, and if it still works the effect is structural rather than a restatement of spectral
bias. **Nobody has run it.**

### 5.5 Where rain actually lives in the spectrum

The standard premise of the deraining line is that rain is high-frequency -- *"the main
structures of an image are usually of low frequency while details, such as rain streaks, are
often of high frequency"*, the motivation for bilateral-filter decomposition and for most
wavelet deraining. But the physical model has a second component: **rain accumulation (the
veiling effect) is fog-like and sits in mid and low frequencies**, and modern analyses say so
directly -- AFENet's DCT study over 1000+ pairs
([arXiv 2407.14292](https://arxiv.org/abs/2407.14292)) reports rain streaks in high
frequencies with *rain accumulation and raindrops in mid and low frequencies*. Their Figure 2
plots rainy-vs-clean MSE per DCT band; read off the bars, low is about 0.0135 against mid
0.004 and high 0.002 -- **roughly 3x the mid band and 7x the high band, i.e. about 69% of the
degradation MSE in the lowest of three bands.** The paper does not tabulate these, so the
ordering and rough ratio are trustworthy and the third decimal is not. Heavy-rain
restoration work models the veiling term explicitly with an atmospheric-scattering term
([arXiv 1904.05050](https://arxiv.org/pdf/1904.05050)), and RESCAN's own rain model
(`O = (1-sum a_i)B + a_0 A + sum a_i R^i`) carries an atmospheric-light term for the same
reason.

**This is the reconciliation our measurement needs.** Our student-minus-teacher MSE excess on
derain is 20.1 / 55.1 / 15.5 / 7.9 / 1.3 / 0.1 % from lowest band to highest -- 75% in the two
lowest bands. That is not a contradiction of "rain streaks are high frequency"; it is a
statement about *what the student fails to copy from the teacher*, which is the low-frequency
veiling/contrast component, not the streaks. The literature is consistent with our numbers,
but only if the low-frequency part is attributed to accumulation rather than to streaks. **No
paper decomposes a student-teacher gap by band, so nothing directly corroborates our figure**
-- AFENet measures degradation energy (rainy vs clean), we measure residual model error
(student vs teacher). Agreement in direction between two different quantities is convergence,
not duplication, and it disarms the obvious reviewer objection that "rain is high frequency,
so your band decomposition must be wrong."

There is also a deraining architecture built specifically around the low-frequency
approximation subbands -- WAAR, *Wavelet Approximation-Aware Residual Network for Single Image
Deraining* ([IEEE TIP 2023](https://ieeexplore.ieee.org/document/10227544/)) -- whose modules
exist to *"aid the low-frequency networks at each level."* Paywalled; abstract only; **its
ablation numbers are unverified.**

### 5.6 Symmetry breaking: the argument nobody in restoration makes

Our reason for wanting a cascade is not depth. It is that our parallel bands were
**exchangeable** -- `theory/band_decomposition.md` Proposition 4.1: if a band-index permutation
leaves the block's function invariant and the loss is invariant, the gradient is equivariant,
so identically-initialised bands can never separate, and which band does what is decided by
gate-init noise. Measured consequence: cross-seed band-gain correlations of +0.056, -0.083,
-0.070, +0.086, and a +/-0.42 dB coin flip.

**No image-restoration paper found makes this argument.** The closest support is generic:
permutation symmetry of parallel units is a standard non-identifiability result -- *"discrete
symmetries ... replicate [minima], creating many functionally identical copies throughout the
parameter space"* and *"the number of permutation-equivalent minima grows factorially with
width"*
([Symmetry in Neural Network Parameter Spaces, arXiv 2506.13018](https://arxiv.org/html/2506.13018v2),
Sec. 3.2; see also
[arXiv 2606.04754](https://arxiv.org/html/2606.04754) on symmetry breaking and neuron
identifiability across independent runs) -- and the mixture-of-experts literature, where
exchangeable parallel experts are known to require an explicit auxiliary balancing loss to
avoid collapse ([arXiv 2408.15664](https://arxiv.org/abs/2408.15664),
[representation collapse of sparse MoE, arXiv 2204.09179](https://arxiv.org/pdf/2204.09179)).

**A cascade breaks the symmetry structurally: stage 1 is not stage 2, because stage 2 sees
stage 1's output and stage 1 does not see stage 2's.** That is a real, mechanical argument for
sequencing that is independent of depth, and it is the only argument in this review that is
not already refuted by MSSNet Table 3. It is also, as far as we can find, **unpublished** --
which makes it a contribution rather than a citation, and means the burden of demonstrating it
is entirely ours. The demonstration is cheap and we already have the instrument: **train the
cascade twice and measure cross-seed correlation of per-stage gains.** If sequencing works for
the reason we think, that correlation must go from ~0 to near 1. That is a stronger and more
falsifiable claim than a PSNR delta, and it does not require clearing a reproducibility floor.

---

## 6. DECISION

### (a) Method vs what is staged vs ablation quality vs NPU

"Ablation quality" is graded against one question only: **does the paper isolate sequencing
from depth?** DEPTH-ONLY means the stage count and the parameter count move together.

| method | what is actually staged | ablation quality | NPU |
|---|---|---|---|
| [RESCAN](https://arxiv.org/abs/1807.05698) | rain-streak layers | **matched-ish, and NEGATIVE**: staging without cross-stage state is worse than one shot (23.36/22.81 vs 23.45/23.56) | amber (ConvGRU/LSTM state) |
| [PReNet](https://arxiv.org/abs/1901.09221) | refinement at full res | **param-matched (95,107 vs 94,979): +0.91 dB for cross-stage state**; T sweep at fixed params | green |
| [MPRNet](https://openaccess.thecvf.com/content/CVPR2021/papers/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.pdf) | refinement + patch schedule | **DEPTH-ONLY** (5.6 / 11.3 / 20.1 M for 1/2/3 stages) | **green** (SAM/CSFF = Conv+Sigmoid+Mul+Add) |
| [AFENet](https://arxiv.org/abs/2407.14292) | parallel bands, low->high interaction | interaction ablated at fixed modules: **0.29 dB** | split: FDM green, FEM red (MatMul+Softmax+GELU) |
| [ISTA-Net(+)](https://arxiv.org/pdf/1706.07929) | ISTA iterations | depth curve only (no table); sharing table at fixed depth | **green** (rewrite soft-threshold as two Relus) |
| [USRNet](https://arxiv.org/pdf/2003.10428) | solver alternation | DEPTH-ONLY, confounded (K=8 vs 5) | **red** -- FFT + complex division in every stage |
| [ADMM-Net](https://arxiv.org/pdf/1705.06869) | ADMM iterations | **approx. param-matched: stages beat inner depth by 0.18 dB** | **red** -- FFT per stage |
| [RCDNet](https://arxiv.org/pdf/2005.01333) | dictionary iterations | DEPTH-ONLY, invalid baseline (S=0 is one conv) | amber (17 full-res stages) |
| [DGUNet](https://arxiv.org/pdf/2204.13348) | PGD iterations | **depth-matched: 0.55 dB for the between-stage operator, vs 1.60 dB for depth** | green but expensive |
| [TNRD](https://arxiv.org/abs/1508.02848) | filter+shrinkage iterations | stage sweep, saturates at T=5; nonlinearity credited | green |
| [MSSNet](https://arxiv.org/pdf/2202.09652) | scale x stage, separated | **params matched to 0.2%: cascade ties single-scale at 0.01 dB; allocation at matched MACs worth 0.31 dB** | **green** (pixel-unshuffle = Reshape/Transpose) |
| [MIMO-UNet](https://openaccess.thecvf.com/content/ICCV2021/papers/Cho_Rethinking_Coarse-To-Fine_Approach_in_Single_Image_Deblurring_ICCV_2021_paper.pdf) | nothing (multi-scale supervision) | param-matched vs SRN cascade: **single net +1.47 dB, 43x faster** | **green** (its FFT is loss-only) |
| [SRN](https://openaccess.thecvf.com/content_cvpr_2018/papers/Tao_Scale-Recurrent_Network_for_CVPR_2018_paper.pdf) | scale pyramid | **param- and layer-matched: +0.86 dB for staging (FLOPs ~1.31x)**; shared beats unshared | amber (ConvLSTM needs Tanh) |
| [DMPHN](https://ar5iv.labs.arxiv.org/html/1904.03468) | patches, fine->coarse | DEPTH-ONLY; but accidental reverse-direction evidence | green |
| [NAFNet](https://ar5iv.labs.arxiv.org/html/2204.04676) | nothing (single stage) | not a sequencing test; beats MPRNet by 0.38 dB at 8.4% MACs | **green in practice** -- our audit: 6.110 ms, 100% NPU |
| [DeepRFT](https://ar5iv.labs.arxiv.org/html/2111.11745) | nothing (parallel FFT branch) | n/a -- frequently miscited as band-sequential | **red** (FFT) |
| [LapSRN / MS-LapSRN](https://arxiv.org/abs/1710.01992) | scale octaves | **depth-matched (journal only): +0.70/+0.43 dB**; sharing across levels free | green (swap ConvTranspose) |
| [MWCNN](https://arxiv.org/abs/1907.03128) | resolution; bands joint | **depth-matched vs learnable downsampling: +0.33..0.54 dB**; and **DCF per-band separation loses 0.41-0.88 dB** | **green** (Haar = fixed strided conv) |
| [PT-MWRN](https://arxiv.org/abs/2010.12422) | training curriculum over scales | same net, same params: **+0.03 dB** | green, training-only |
| [Wave-Mamba](https://arxiv.org/abs/2408.01276) | **bands, low->high, conditional** | conditioning confounded with an extra block | **red** (softmax, Top-1 gather, scan) |
| [ERR / IERR](https://arxiv.org/abs/2604.15654) | **bands: DC -> low -> high** | **no matched one-shot; but "no progressive residual" = 0.58 dB at fixed modules** | amber/red (KAN; DCT itself is legal) |
| [UHD-Processer](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_UHD-processer_Unified_UHD_Image_Restoration_with_Progressive_Frequency_Learning_and_CVPR_2025_paper.html) | **frequency curriculum, low->high** | **unverified -- CVF 403, could not read the ablations** | curriculum is training-only |
| [WAVE](https://arxiv.org/abs/2608.25302) | wavelet levels, coarse-first | **the only ORDER ablation: 4.57 vs 4.79 RMSE** | amber |
| [SFNet/FSNet](https://github.com/c-yn/SFNet) | parallel bands | none | amber -- **not FFT**; blocked by unfold + dynamic filters |

### (b) Does sequencing itself have evidence, separate from depth?

**Weakly, and mostly not.** Six controlled experiments exist. Sorted by how well they isolate
sequencing:

| experiment | what is matched | result |
|---|---|---|
| **MSSNet Tab. 3** | params to 0.2% | cascade **ties** single-scale: 31.58 vs 31.59 |
| **MSSNet Tab. 5** | params **and** MACs exactly | **0.31 dB** from stage *allocation* |
| **SRN Tab. 1** | params, conv-layer count (FLOPs 1.31x) | **+0.86 dB** for scale-staging |
| **MS-LapSRN Tab. 2** | depth (journal); params unreported | **+0.70 / +0.43 dB** for the pyramid |
| **ADMM-Net Tab. 5** | params, approximately | **+0.18 dB** for stages over inner depth |
| **PT-MWRN Tab. III** | same network, training only | **+0.03 dB** |

Against these: MPRNet, RCDNet, DGUNet Table 5, DMPHN and ERR Table XX all report stage sweeps
in which capacity rises with stage count, and all of them conclude that staging is validated.
It is not. In DGUNet the two numbers sit in the same paper: **depth 3->9 stages = +1.60 dB;
the sequencing mechanism at fixed depth = +0.55 dB.**

**The consistent finding is not about sequencing at all. It is about what flows between
stages:**

| paper | control | value of the inter-stage link |
|---|---|---|
| RESCAN Tab. 4 | staged, state removed | **negative** (-0.09 / -0.75 dB vs one shot) |
| PReNet | PRN vs PReNet_r, params matched | **+0.91 dB** |
| PReNet | drop re-injection of the input | **+0.55 dB** |
| SRN Tab. 1 | w/o R -> ConvLSTM | **+0.72 dB** |
| DGUNet Tab. 6 | delete FGDM at fixed depth | **+0.55 dB** |
| ERR Tab. XVI | delete progressive residual | **+0.58 dB** |
| AFENet Tab. IV | delete band interaction | **+0.29 dB** |

Seven independent papers, four architecture families, one answer. **A cascade whose stages are
merely adjacent buys nothing; a cascade whose stages exchange state, the running
reconstruction, or a physics step buys 0.3-0.9 dB.** If we build this, the inter-stage path is
the design, and the staging is only the scaffold that holds it.

**And the one argument for sequencing that the literature does not test is ours.** MSSNet
Table 3 refutes "a cascade represents more"; it does not touch "a cascade *identifies* what a
parallel bank cannot." Our bands failed because they were exchangeable
(`theory/band_decomposition.md` Prop. 4.1: cross-seed gain correlations +0.056, -0.083,
-0.070, +0.086, a +/-0.42 dB coin flip). A cascade breaks that permutation symmetry
structurally. **No restoration paper makes this argument**; the support is generic
([arXiv 2506.13018](https://arxiv.org/html/2506.13018v2) on permutation symmetry replicating
minima; the MoE collapse literature,
[arXiv 2204.09179](https://arxiv.org/pdf/2204.09179)). That makes it a contribution, and it
means we must demonstrate it ourselves -- **and the demonstration is a cross-seed correlation,
not a PSNR delta.** That is the right primary endpoint: it is not gated on clearing a
reproducibility floor, and our floors are large enough that a PSNR endpoint would need a
0.2 dB effect on derain to be reportable, larger than any matched-control effect in the table
above except SRN's.

### (c) What order does the evidence support?

**Low frequency first.** Unanimously in direction, thinly in evidence:

- every frequency-progressive design goes low-to-high: ERR (DC -> low -> high), Wave-Mamba
  (LL restored first, then conditions the high subbands), AFENet (*"progressively leveraging
  the enhanced lower-frequency representations to enhance the higher-frequency components"*),
  UHD-Processer's curriculum, PSR-SRN, PT-MWRN;
- the only paper that **reverses** the order and reports it (WAVE, Table 5) finds coarse-first
  better, 4.57 vs 4.79 RMSE -- one dataset, one run, different task, unverified;
- Wave-Mamba's high-frequency-only settings collapse to 10-12 dB, and ERR's Table XVI shows
  removing the low-frequency restorer costs the most SSIM of any single stage;
- the F-Principle says networks fit low frequencies first anyway.

**This agrees with our measurement** (derain band excess 20.1 / 55.1 / 15.5 / 7.9 / 1.3 /
0.1 % low to high; 75% in the two lowest bands) and with AFENet's independent DCT measurement
of rainy-vs-clean MSE (~69% in the lowest of three bands).

**But note how weak the agreement is.** Nobody except WAVE tested the reverse, and the
F-Principle predicts that a low-first order is what the optimiser would do unprompted -- so a
low-first cascade may be buying much less than its authors think. **The informative experiment
is high-band-first**, and it is unrun. If we run both directions at matched parameters we will
be the first in this literature to report it; if the difference is inside our floor, that is
itself the honest and publishable answer.

### (d) What contradicts our measurements

1. **MWCNN's DCF result is the direct threat.** *"Independent processing of subbands is not
   suitable for image restoration"* -- 0.41 dB on Set12, 0.88 dB on Urban100 against a design
   that gives each subband its own network. Our cascade is not DCF, because later stages see
   earlier output, and DCF+R recovers most of the gap with residual links alone. **Mitigation
   is structural and it is not optional: every stage must see the full running reconstruction,
   not only its band.** PReNet (+0.55 dB for re-injecting the input at every stage) and
   MSSNet's receptive-field argument (*"restoring detail at one pixel inevitably needs to
   aggregate information spread over an area of the blur size regardless of a result from the
   previous scale"*) say the same thing from two other directions.
2. **MSSNet Table 3 contradicts the plain "cascades are better" story** at the cleanest
   parameter match in the field: 0.01 dB. Any framing of our contribution as "sequencing beats
   one-shot" is already refuted. The framing that survives is "sequencing breaks the
   band-assignment symmetry that made our one-shot block a coin flip."
3. **The oracle ceiling still binds, and the literature does not lift it.** Our oracle linear
   frequency filter is worth +0.68 dB dehaze / +0.87 dB derain, against cross-seed bands of
   +/-1.301 and +/-0.378. **A cascade of linear filters is a linear filter**, so any purely
   linear band cascade inherits that ceiling exactly. The unfolding survey states this as the
   family's defining structure -- *"a linear mapping followed by a non-linear operation"* --
   and TNRD's own verdict is that *"the most critical factor ... lies in the adjustable
   influence functions"*, i.e. the nonlinearity, not the cascade. **So the design question is
   not "how many bands" but "what nonlinearity sits between them", and the honest statement of
   our headroom is that the linear part is capped at +0.87 dB derain and only the inter-stage
   nonlinearity can exceed it.** Nothing in this review measures how much the nonlinearity is
   worth in a *band* cascade specifically -- ISTA-Net's ReLU ablation is a figure with no dB.
4. **The F-Principle predicts the opposite sign of our band decomposition, and that is good
   for us.** If our student's residual gap were an optimisation-order artefact, spectral bias
   says the low frequencies would be the *converged* part and the high frequencies the
   unconverged one. We measure the reverse: 75% of the excess is in the two lowest bands.
   That is evidence the gap is a **degradation-structure effect (rain veiling / accumulation,
   which is low-frequency by physics)** rather than a training-order effect -- and therefore
   evidence that an explicit low-band stage is doing something the optimiser does not do on
   its own. This is the strongest form of our motivation and it should be stated this way.
5. **Nothing contradicts the exchangeability finding, because nobody has looked.** No paper in
   this review reports cross-seed correlation of learned band roles. Our +/-0.42 dB coin flip
   is unreplicated in the literature in both senses: nobody has reproduced it and nobody has
   ruled it out.
6. **One number in our own file needs correcting against our own data.** A paper-level reading
   of NAFNet and HINet says their normalisation layers (Sqrt/Div) break export.
   `evidence/export_audit_ten.md` records **NAFNet exporting at 6.110 ms, 100% NPU**. The
   conservative allow-list understates the toolchain. What actually blocks, in our own
   measurements and in this literature alike, is `fft_rfft2`, value-dependent slicing,
   tensor-indexed routing and deformable convolution. **Do not reject a design on a
   paper-level op audit that our own exporter has already contradicted.**

### (e) What this implies for the build

Stated as constraints, not as a plan:

- **The inter-stage path is the mechanism.** Seven papers agree. Budget for it: previous
  output *plus* the original degraded input at every stage (PReNet +0.55 dB), and a
  nonlinearity between stages that is not just a residual add.
- **Share weights across stages.** MS-LapSRN: half the parameters for 0.01 dB. ISTA-Net+: the
  benefit of unsharing is carried by 18 per-stage **scalars**, not per-stage convolutions
  (0.83 dB from the scalars, 0.21 dB from 9x the parameters). SRN: shared beats unshared
  outright. DMPHN and MSSNet disagree, so this is unsettled -- but shared-with-per-stage-scalars
  is the design the evidence points to, and it makes the matched-parameter ablation trivial to
  construct honestly.
- **Split with strided convolutions or a fixed Haar lift, not a transform.** AFENet's FDM
  (`Conv` stride 2 / `Resize` / `Sub`) is ONNX-clean and beat DCT by 1.23 dB in their own S2
  ablation; Haar is a fixed strided depthwise conv. Both are legal; FFT is not, and it is
  precisely what fails in our own export audit for four of ten recent methods.
- **Try the cheap version first.** MIMO-UNet gets band-targeted supervision from a frequency
  loss that exists only in training (+0.27 dB, its single largest ablation term) and never
  appears in the graph; PT-MWRN's whole contribution is a training curriculum; WGSR and Focal
  Frequency Loss are loss-only. Given our band decomposition, **a band-weighted loss is the
  matched-parameter null hypothesis for the entire cascade idea, and a reviewer will ask why we
  did not run it.** We should run it, and we should be the ones to report if it captures most
  of the gain.
- **Pre-register above the floor.** PT-MWRN's progressive gain is 0.03 dB; ERR's per-component
  steps are ~0.1 dB; MPRNet's CSFF is 0.18 dB; MSSNet's cleanest matched result is 0.01 dB.
  Our derain floors are 0.108-0.192 dB. **A PSNR bar below ~0.2 dB on derain is not defensible
  on our infrastructure**, which is a second reason to make cross-seed band-role correlation
  the primary endpoint and PSNR the secondary one.

### (f) Open items -- things we could not verify

- **UHD-Processer (CVPR 2025) full text and ablations.** CVF openaccess returns 403 to us and
  there is no arXiv version. It is the closest published work to our thesis at a top venue. If
  it contains a matched non-progressive control, our novelty claim narrows. **Highest-priority
  follow-up; get the PDF another way before writing related work.**
- **ISTA-Net's ReLU ablation** is a figure with no dB values. Do not cite a number for it.
- **CSF (Schmidt & Roth 2014)**: self-signed certificate on the author's host, 403 on CVF.
  No numbers cited here.
- **WAVE Table 5** (the only order ablation) came from a single fetch and was not
  cross-checked.
- **DGUNet vs DGUNet+ parameter counts**, MS-LapSRN Table 2 parameter counts, and MWCNN
  Table V parameter counts are all unreported by their papers.
- **DWSR, Wavelet-SRNet, WGSR, WAAR, PSR-SRN**: text inaccessible (403 or paywalled);
  abstract-level only, ablations unverified.
- Several openaccess.thecvf.com PDFs return 403 to this machine; where a number is marked
  *(from PDF)* it was read off the camera-ready by a fetch that succeeded, and where it is
  marked ar5iv it was not.

---

*Method note: web-sourced 2026-09-08. Paper texts were read from arXiv HTML/ar5iv or the
camera-ready PDF wherever the host allowed it; `openaccess.thecvf.com` returns 403 to this
machine for several papers, and those are flagged in place. No training run was started and
no file outside `cvpr2027/lit/` was touched.*
