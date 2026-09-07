# Frequency blocks in restoration: what the literature establishes, and what our own mathematics adds

Written 2026-09-07, as a decision input for redesigning DFMG. Web-sourced, cross-checked
against our own derivations and measurements. The question is narrow: **which mechanism
actually carries the reported gains, and which could run on a mobile NPU.**

## 1. What the literature does establish

**Rain is anisotropic; almost nothing else in restoration is.** This is the standard premise
of directional deraining, stated explicitly: directional rain streaks are anisotropic while
natural clean images are isotropic. It motivates anisotropic total-variation decomposition,
rain-direction estimation followed by a spatial transform to vertical streaks, and
**directional convolutions to catch streak orientation locally**.
Sources: [Structural Residual Learning](https://arxiv.org/pdf/2005.09228),
[Unsupervised Image Deraining](https://arxiv.org/pdf/2203.13699),
[gradient-domain decorrelation](https://www.sciencedirect.com/science/article/abs/pii/S0031320318300700),
[Rethinking Image Deraining via Rain Streaks and Vapors](https://vision.sjtu.edu.cn/files/eccv2020_deraining.pdf).

**Explicit band splitting works, in audio.** BSRNN splits the spectrogram into customisable
subbands and interleaves band-level and sequence-level modelling. The stated reasons it
works are worth extracting because they are mechanism, not architecture: (i) **per-band
statistics are better estimated** given a moderate number of subbands; (ii) processing can
be **selected per band**, matching each band's characteristics; (iii) the model can focus on
the frequency components that matter for a given source.
Source: [Music Source Separation with Band-split RNN](https://arxiv.org/abs/2209.15174),
[TASLP version](https://ieeexplore.ieee.org/document/10121418/).

## 2. What it does NOT establish

- **No direct transfer of band-split to 2D vision was found.** The audio evidence is strong
  and the analogy is appealing, but it is an analogy. Anyone citing BSRNN as evidence that
  band splitting helps image restoration is extrapolating across a domain where the
  frequency axis has a different meaning: in audio, bands separate *sources*; in images,
  bands separate *scales*, and both the degradation and the content occupy all of them.
- **Ablation quality is poor.** Across the frequency-restoration line, the gain is typically
  attributed to the frequency mechanism by assertion rather than by an ablation isolating it.
- **Seed variance is essentially never reported.** This matters more for us than for the
  authors: our cross-seed bands are +/-1.301 dB dehaze and +/-0.378 dB derain, and we have
  now watched a +0.42 dB "significant" frequency result reverse sign on reseed.

## 3. Where the literature and our mathematics agree

The directional-deraining line and our own derivation converge on the same object from
opposite directions.

| the literature says | our mathematics / measurement says |
|---|---|
| rain is anisotropic, clean images are not; use directional convolutions | orientation is worth **+0.009 dB denoise, +0.001 dB haze**, and the entire gain is on rain |
| oriented filtering is the right tool for streaks | separable **oriented** geometry gives 98.3% degradation ID vs radial 97.5% vs square 93.3% |
| directional convolutions are applied densely | **oriented atoms are EXACTLY rank 2** (residual 1.14e-16), so a separable bank is exact at every angle |

That last row is where we go past the published work. The literature applies directional
convolutions as **dense** kernels. Our derivation shows the oriented atoms it uses are
exactly rank 2 -- an oriented DoG-1 at any angle factorises exactly (residual 4.44e-16) --
so the same operator costs `2rk` instead of `k^2`. Measured on our student: dense k=11 is
**+13.15% MACs and over budget**, while **rank-2 separable k=11 is +5.36%, cheaper than the
dense k=7 we have been running**, and exact at every orientation rather than at a sampled
subset. Radial atoms, by contrast, are full rank (rank-2 residual 1.24e-01) and genuinely
expensive.

**The cost framing is our contribution, not the literature's.** Papers report parameter
counts. For these blocks parameters are the wrong currency: k=7 to k=11 is **+0.12% params
but +7.3% MACs**, because the cost is `B*C*k^2*H*W` at the highest-resolution stages.

## 4. Where the literature CONTRADICTS our measurements

This is the most useful section, and there is a real tension.

**The literature treats frequency decomposition as broadly useful across restoration tasks.
Our measurements say it cannot be demonstrated on two of our three.** The oracle *linear*
frequency filter -- the best any such block could do -- is worth **+0.68 dB dehaze / +0.87 dB
derain** on our data. Against cross-seed bands of +/-1.301 and +/-0.378, dehaze is
**unmeasurable in principle** and derain is the only task where a frequency block can be
shown to work at all. Papers reporting frequency-block gains on dehazing at the 0.1-0.5 dB
scale, without seed variance, are reporting numbers our own protocol could not distinguish
from noise.

Our derivation also explains *why* the effect is confined to rain, which the literature
asserts empirically: for white input, `E[P_b] = sigma^2 * ||g_b||^2` (verified 4.16e-3 over
200 fields), so **band power is orientation-blind on isotropic input by construction**.
Measured band separation is 1.008 on white noise against 3.379 on rain. Orientation-selective
machinery has nothing to select on an isotropic degradation, and noise and haze are isotropic.

**Second contradiction, smaller but sharp.** AdaIR's frequency module is the most-cited
recent instance of "adaptive frequency mining" in all-in-one restoration. In the released
checkpoint it is **inert**; repaired and fine-tuned, its adaptive mask is **86% explained by
mean image luminance** (corr +0.922) and is **blind to additive noise** -- the degradation
with the flattest spectrum. A mechanism described as frequency-adaptive is, on measurement,
a brightness detector.

## 5. What is worth borrowing

1. **Directional/oriented filtering, made separable.** The literature's mechanism, our cost
   structure. Take the oriented-atom family; implement it rank-2 separable rather than
   dense. Target derain specifically, since that is the only place it can pay.
2. **BSRNN's per-band *statistics* argument, not its architecture.** The transferable idea is
   that each band gets its own processing and its own normalisation, because per-band
   statistics are better conditioned than global ones. That maps directly onto our measured
   defect: 5.4-5.9 decades of unnormalised band power entering a sigmoid, with 49% of gates
   saturated. Within-channel-across-bands normalisation takes that to 0.94 decades and **0%
   saturation**. What does not transfer is the recurrent band-level model, which needs MatMul.
3. **Phase, which none of this literature uses.** Band power is provably phase-blind
   (residual 3.43e-16 under phase randomisation at fixed magnitude). The cheapest NPU-legal
   phase-sensitive statistic we derived is `kappa = mean[A] / sqrt(mean[A^2])` over a Gabor
   even/odd quadrature pair, which separates rain from its phase-randomised surrogate by
   **+25.9% at identical band power**. Note the design constraint that would have bitten: the
   quadrature pair must be **Gabor even/odd** (0.068% envelope ripple), not DoG-2/DoG-1
   (85.9%). And `atan2` is unavailable, so no explicit phase angle -- only phase-sensitive
   scalars.

## 6. What none of this licenses

- No PSNR prediction. The oracle bounds any *linear* frequency filter at +0.87 dB derain,
  and a learned block is not guaranteed to reach an oracle.
- Cheaper MACs do not automatically mean cheaper latency on an NPU; that needs a device
  profile, and two audited methods compile in FP32 yet fail INT8 compilation entirely.
- `kappa` is proven phase-*sensitive*, not proven *useful* for restoration.
- The rank-2 exactness holds for Gaussian-envelope steerable atoms, not for arbitrary learned
  filters, so it is a constraint on the design rather than a free property.
- Above all: our own block has **never been tested as designed**. Every DFMG arm carried a
  layout bug leaving each channel with one distinct filter of four. The comparison above is
  against a design we have not yet run.
