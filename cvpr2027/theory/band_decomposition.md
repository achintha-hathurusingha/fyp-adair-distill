# A learnable frequency-band decomposition an NPU can afford

Derivation, not a survey. Every identity below is verified numerically in float64 by
`scripts/band_math_verify.py` (sections V1-V15; run it, it takes ~20 s on CPU and starts
nothing). Residuals are quoted inline in the style of the two identities this work builds
on. **An identity claimed but unverified is not used.**

Written 2026-09-07. No file under `src/` was modified and no training run was started.

Reproduce:

```
ssh minura@192.248.10.68
cd /home/minura/fyp-adair-distill
/home/minura/venvs/sots-audit/bin/python scripts/band_math_verify.py
```

---

## 0. TL;DR

**Where the cost goes.** A dense depthwise band bank costs $B C k^2 HW$ at the two
highest-resolution decoder stages. The MAC model in §3.5 reproduces the gate's two measured
numbers to **1.8e-3 and 2.9e-3 percentage points** (+5.868 % predicted vs +5.87 % measured at
$k{=}7$; +13.153 % vs +13.15 % at $k{=}11$), so the algebra below can be trusted to cost
designs that have not been built.

**The central result.** *A $k\times k$ kernel is a sum of $r$ separable terms iff its matrix
rank is $r$*, and every oriented atom we actually want has rank 2 or 3:

| atom | exact rank | rank-2 residual, $k{=}11$ |
|---|---:|---:|
| isotropic Gaussian (low-pass) | 1 | 2.82e-17 |
| axis-aligned ideal band-pass | 1 | 4.82e-17 |
| **oriented DoG-1 (odd), any angle** | **2** | **1.14e-16** |
| oriented Gabor, even or odd, any angle | 2 | 1.60e-16 / 1.88e-16 |
| oriented DoG-2 (even), any angle | 3 | 1.64e-01 |
| **radial (isotropic) ideal band-pass** | **full** | **1.24e-01** |

So the geometry our own measurements prefer — **separable oriented 98.3 % degradation-ID vs
radial 97.5 % vs square 93.3 %** — is *also* the cheap geometry, and the geometry that is
expensive (radial) is the one that measures worse. Rank-$r$ separable costs $2rk$ MACs per
pixel per channel against $k^2$ dense: at $k{=}11$ that is 44 vs 121, **2.75x**.

**Two defects the layout fix does not cure.**

1. **The oriented init is still rank-deficient.** Three first-order oriented atoms at
   0/60/120 deg span a **2-dimensional** space (V15a, residual 4.44e-16), so after the
   band/channel index fix the bank's Gram still has $\lambda_{\min} = 7.77\text{e-}16$ — rank 3,
   not 4. Bands 1-3 remain linearly dependent and the gate still has fewer effective oriented
   degrees of freedom than it has gains.
2. **Band power is provably orientation-blind on isotropic input.** $\mathbb{E}[P_b] =
   \sigma^2\|g_b\|_2^2$ for white $x$ (verified to 4.16e-3 over 200 fields) — the filter
   *norm*, not its shape. An $L_2$-matched oriented bank separates by max/min = **1.008** on
   white noise and **3.379** on rain streaks. Orientation is measurable on rain and on
   nothing else, which is exactly the ordering the project measured from data
   (+0.009 dB denoise, +0.001 haze, the whole geometry gain on derain).

**Phase.** $P_b$ is *exactly* invariant to phase: randomising the phase of a rain field at
fixed $|\hat X|$ changes every band power by **3.43e-16**. The cheapest phase-sensitive scalar
is $\kappa_b = \operatorname{mean}[A_b]/\sqrt{\operatorname{mean}[A_b^2]}$ with
$A_b=\sqrt{a_b^2+b_b^2}$ from a quadrature pair: it separates the same two fields by
**0.179 (+25.9 %)** at identical band power. Structure-tensor coherence, which I expected to
be a phase statistic, **is not** — it is quadratic, so it moves by only 0.0048 (-0.6 %) under
phase randomisation. It is an *anisotropy* statistic (gap 0.121 rain vs isotropic). The two
are complementary; neither substitutes for the other.

**What to build (§8).** Merge-path bank = 5 learnable oriented atoms spanning the order-1 and
order-2 steerable spaces (13 separable terms total), plus a **free complement band**
$g_0 = \delta - \sum_{b\ge1} g_b$ that costs one `Sub` and no convolution and makes the
partition of unity exact by construction (residual 0.0e+00). At $k{=}9$ that is **+6.88 %
MACs** — inside the +8.00 % gate budget, with six bands, exact coverage of every orientation,
and $\lambda_{\min}(G) = 0.324$ at step 0.

**What does not follow: §10.** In particular this derivation predicts no PSNR.

---

## 1. Setup and notation

One decoder stage carries $x \in \mathbb{R}^{C\times H\times W}$. A *band bank* is a set of
$B$ depthwise kernels $g_b \in \mathbb{R}^{k\times k}$ (per channel), giving band responses

$$y_b \;=\; g_b * x , \qquad b = 1,\dots,B .$$

A *gate* produces gains $a_b$ from some statistic $T(x)$, and a *merge* recombines:

$$\hat{x} \;=\; \mathcal{M}\Big(\sum_b a_b \odot y_b\Big), \qquad \text{output } = x + \hat x .$$

$\hat g(\omega)$ is the DTFT of $g$, $\omega=(\omega_1,\omega_2)\in[-\pi,\pi)^2$; $\delta$ is
the Kronecker delta; $S_x(\omega)$ is the power spectral density of $x$.

Three structural facts about our situation, which change the answer relative to the textbook
filter-bank problem:

* **The bank is undecimated.** No downsampling, so there are no aliasing terms and the whole
  QMF / perfect-reconstruction machinery collapses to one *linear* condition on
  $\{\hat g_b\}$. This is why §2 is short.
* **The merge is learnable.** Any synthesis filter $h_b$ that a textbook would impose can be
  absorbed by the merge $1\times1$. Only conditions the merge *cannot* absorb are worth
  imposing.
* **The gate is a bottleneck.** $a$ depends on $x$ only through $T(x)$, which in the current
  block is $B{\cdot}C$ pooled scalars. Everything the block can do adaptively is bounded by
  what $T$ can see. §5 and §9 are about that bound.

Cost accounting throughout: MACs per output pixel per channel, multiplied by
$S \equiv \sum_s C_s H_s W_s$ over the two stages the block occupies. For the w24 student
(`configs/train/s11_w24_kd.yaml`, stages $C{=}48$ at $128^2$ and $C{=}24$ at $256^2$),
$S = 2{,}359{,}296$ and the baseline is 9.3275 G MACs at $256^2$.

---

## 2. When is a band split a decomposition?

### 2.1 Three conditions, usually conflated

**(PU) Partition of unity.** $\sum_b \hat g_b(\omega) = 1$ for all $\omega$, equivalently
$\sum_b g_b = \delta$. Then $\sum_b y_b = x$ exactly.

**(PR) Perfect reconstruction.** There exist synthesis filters $h_b$ with
$\sum_b \hat h_b \hat g_b = 1$. PU is the special case $h_b = \delta$.

**(EP) Energy preservation / Parseval tight frame.** $\sum_b |\hat g_b(\omega)|^2 = 1$ for all
$\omega$. Then $\sum_b \|y_b\|^2 = \|x\|^2$: the analysis operator is an isometry, and
$\sum_b P_b(x)$ is the *total* power of $x$.

### 2.2 What each buys, and what breaks without it

| condition | buys | fails without it |
|---|---|---|
| PU | $\sum_b y_b = x$ exactly, so unit gains are the identity; the block is safe at init; the bank is a *reparameterisation* of the identity rather than an arbitrary filter | the block injects a fixed linear distortion at init that the rest of the network must undo; residual-add no longer starts at a fixed point |
| PR (general) | nothing PU does not already give here, because the merge $1\times1$ absorbs any $h_b$ | — |
| EP | $\sum_b P_b = \|x\|^2$, so the band-power vector is a genuine *distribution* over bands and the gate input is bounded and interpretable | the "spectrum" the gate reads has a per-band scale set by $\|g_b\|_2$, not by the image — the first term in the conditioning defect of §7 |

### 2.3 PU and EP cannot both hold with finite support

**Lemma.** For $p_b \ge 0$ with $\sum_b p_b = 1$: $\sum_b p_b^2 \le \max_b p_b \le 1$, with
equality iff $p$ is one-hot.

*Proof.* $\sum_b p_b^2 \le (\max_b p_b)\sum_b p_b = \max_b p_b \le 1$; the first inequality is
strict unless every $p_b \in \{0, \max_b p_b\}$, the second unless $\max_b p_b = 1$. $\square$

Verified over $2\times10^5$ random simplex draws: $\max_p (\sum_b p_b^2 - \max_b p_b) =
0.0\text{e+}00$; restricted to draws with $\max_b p_b < 0.99$, the supremum of $\sum p_b^2$ falls
short of 1 by $3.56\text{e-}02$.

**Corollary.** A bank with non-negative frequency responses that partitions unity is a tight
frame *only where it is brick-wall*. A brick-wall response is an ideal indicator, whose
inverse transform has sinc-like decay and infinite support. **Finite support forces a choice
between PU and Parseval.**

Verified directly: the ideal 4-band brick-wall bank satisfies both to 0.0e+00 / 0.0e+00; a
telescoping finite bank satisfies PU to 5.55e-16 and misses EP by 1.4533e+00.

**Decision: take PU, and repair the EP consequence on the gain path (§7).** PU is the one
that is free and structural; EP is worth having only for its effect on the *gate input*, and
that effect can be bought by normalising the statistic instead of constraining the bank.

### 2.4 Two constructions that make PU structural, i.e. survive learning

**(a) Telescoping.** Let $L_0 = \delta$, $L_j = \ell_j * L_{j-1}$ for arbitrary learnable
$\ell_j$, and

$$g_b = L_{b-1} - L_b \;\; (b < K), \qquad g_K = L_{K-1}.$$

Then $\sum_b g_b = L_0 = \delta$ for *any* $\ell_j$. Verified with deliberately non-blur random
$\ell_j$: $\max|\sum_b g_b - \delta| = 6.94\text{e-}18$ in the kernel domain,
$\max|\sum_b y_b - x| = 1.33\text{e-}15$ in the signal domain. This is the K-band
generalisation of `SeparableBandGate`'s `high = x - low`.

**(b) Complement band.** Let $g_1,\dots,g_{B-1}$ be arbitrary learnable atoms and define

$$g_0 \;=\; \delta - \sum_{b\ge1} g_b \quad\Longrightarrow\quad y_0 \;=\; x - \sum_{b\ge1} y_b .$$

PU is exact by construction (residual $0.0\text{e+}00$; signal-domain 5.68e-14), and **band 0
costs one `Sub` and no convolution at all.** This is strictly better than (a) here: it leaves
every learnable degree of freedom in the oriented atoms, where §4 says it is needed, and it
removes one band's worth of MACs from the bank.

### 2.5 The tension: PU makes the identity reachable

Under PU, $a_b \equiv 1$ gives $\hat x = x$ exactly (verified, 1.33e-15), and in general

$$\hat x - x \;=\; \sum_b (a_b - 1)\, y_b \tag{2.1}$$

(verified, 1.33e-15). So the null hypothesis "the block does nothing" is an interior,
smoothly reachable point of the hypothesis class. **Good for stability, bad for
measurability** — with an oracle ceiling of +0.87 dB on derain, a block that spends training
near the identity is unfalsifiable.

**But that is not what we were measuring.** Define the *block action ratio*
$\rho = \|\hat x - x\| / \|x\|$. Forensics on the trained checkpoints put
$\rho \in [0.29, 0.81]$: the deployed block was far from the identity. So "we measured nothing
because the block did nothing" is **refuted**, and the diagnosis stays where the layout bug
put it.

There is a second, sharper distinction that (2.1) makes available. Split
$a_b(x) = \bar a_b + \tilde a_b(x)$ with $\bar a_b = \mathbb{E}_x[a_b(x)]$. The mean part is a
constant, so $\sum_b \bar a_b g_b$ is a *static* kernel — absorbable by any neighbouring
convolution, and therefore no new capability at all. Only $\tilde a_b(x)$ is new. Define the

$$\textbf{adaptivity ratio}\qquad
\alpha \;=\; \frac{\mathbb{E}_x\big\|\sum_b \tilde a_b(x)\,y_b(x)\big\|^2}
                  {\mathbb{E}_x\big\|\sum_b a_b(x)\,y_b(x)\big\|^2} \;\in[0,1] . \tag{2.2}$$

$\alpha$ is the fraction of the block's output that no static convolution can reproduce. It
is measurable at inference with a frozen block and no training (§9), and it is the honest
answer to "is this block doing anything a plain conv could not". A block with $\rho = 0.8$
and $\alpha = 0.01$ is a very active static filter.

---

## 3. Large effective support, cheaply

### 3.1 Separability is matrix rank

Read $g \in \mathbb{R}^{k\times k}$ as a matrix. $g = \sum_{i=1}^{r} u_i v_i^\top$ iff
$\operatorname{rank}(g) \le r$; each term is a $(k{\times}1)$ then $(1{\times}k)$ pair, so

$$\text{MACs/pixel/channel:}\qquad \text{dense } k^2 \quad\text{vs}\quad \text{rank-}r\ \ 2rk .$$

By Eckart-Young the price of truncating to rank $r$ is exactly
$\big(\sum_{i>r}\sigma_i^2\big)^{1/2} / \|g\|_F$, so "what does separable lose" is precisely
"what is the singular spectrum of the filters we want".

### 3.2 The rank of the atoms we want

Measured (relative Frobenius residual of the best rank-$r$ approximation, $k=11$, oblique
angle 37 deg so no accidental alignment):

| atom | r=1 | r=2 | r=3 | r=4 |
|---|---:|---:|---:|---:|
| isotropic Gaussian (low-pass) | 4.53e-17 | 2.82e-17 | 1.82e-17 | 1.23e-17 |
| DoG-1 oriented (odd) | 6.02e-01 | **1.14e-16** | 7.78e-17 | 6.39e-17 |
| DoG-2 oriented (even) | 5.75e-01 | 1.64e-01 | **1.23e-16** | 9.80e-17 |
| Gabor even, raw | 6.86e-01 | **1.60e-16** | 1.28e-16 | 9.86e-17 |
| Gabor odd, raw | 6.92e-01 | **1.88e-16** | 1.44e-16 | 1.07e-16 |
| Gabor even, DC removed | 6.86e-01 | 1.58e-02 | 1.60e-16 | 1.20e-16 |
| ideal separable (axis-aligned) band-pass | **9.57e-17** | 4.82e-17 | 3.51e-17 | 1.74e-17 |
| ideal **radial** (isotropic) band-pass | 5.11e-01 | 1.24e-01 | 4.20e-02 | 2.07e-02 |

The analytic factorisation of the oriented first derivative, with $g$ isotropic Gaussian and
$d = u\cos\theta + v\sin\theta$:

$$-d\,g \;=\; -\cos\theta\,\big(g_v\big)\otimes\big(u\,g_u\big)\;-\;\sin\theta\,\big(v\,g_v\big)\otimes\big(g_u\big) \tag{3.1}$$

verified to $4.44\text{e-}16$. Two separable terms, at every angle, exactly. Generally, any
(degree-$n$ polynomial in $u,v$) $\times$ (isotropic Gaussian) has rank $\le n+1$: DoG-1 rank 2,
DoG-2 rank 3.

### 3.3 What rank-1 cannot represent

A rank-1 kernel $p(u)q(v)$ has $\hat g(\omega) = \hat p(\omega_1)\hat q(\omega_2)$: a
*separable function of the two frequency coordinates*, so its magnitude level sets are
products of 1-D sets and its passband is always axis-aligned. An oblique lobe at angle
$\theta$ is not of that form. Quantitatively, from (3.1) the two separable terms are
orthogonal with norms $|\cos\theta|$ and $|\sin\theta|$, so

$$\textbf{rank-1 residual of an oriented DoG-1} \;=\; \min\big(|\sin\theta|, |\cos\theta|\big) \tag{3.2}$$

verified to $1.11\text{e-}16$ over $\theta \in \{0,10,20,30,45,60,75,90\}$ deg: exact at 0 and
90 deg, worst (0.7071) at 45 deg.

**So a rank-1 ("fully separable") bank is exactly the axis-aligned family.** This is precisely
what the repaired AdaIR mask is — $M(u,v) = M_v(u)M_h(v)$, verified separable to 1.33e-15 in
V5 — and it is why that mask, and `SeparableBandGate` built on it, cannot express an oblique
orientation at all. **Rank 2 buys every orientation, exactly, for $4k$ instead of $k^2$.**

### 3.4 Two other routes to large support, and why they are worse

**Dilation.** Inserting $d-1$ zeros between taps maps $\hat g(\omega) \mapsto \hat g(d\omega)$
(verified to $4.87\text{e-}16$), which is $2\pi/d$-periodic: a dilated band-pass is a **comb of
$d$ passbands**, not one wider band. Measured at support $11\times11$: a $3\times3$ dilated by
5 puts **3.95 %** of its response energy inside the alias-free zone $|f| \le 1/2d$, against
**68.42 %** for a dense $11\times11$. Dilation buys support at 9 taps but destroys the band
semantics of §2 — the bands no longer tile the plane once. **Rejected for the band bank.**
(It remains fine for a *gate* branch, which has no band obligation.)

**Cascaded small kernels.** $m$ stacked $3\times3$ convolutions reach support $2m+1$ at $9m$
MACs: for support 11, $m=5$, 45 MACs/pixel/channel — between rank-1 (22) and rank-2 (44)
separable at $k{=}11$. No aliasing. Two objections: (i) the merged response is a *product* of
$m$ responses, so zeros multiply and the passband narrows uncontrollably as the stages train;
(ii) more seriously for §4, there is no closed form for the stage kernels that realises a
*specified* oriented atom — installing a prior exactly would require a nonconvex
factorisation. Since §4's whole point is that the init must install a specified,
linearly-independent prior, a parameterisation with no exact init is the wrong tool.
**Rejected.**

### 3.5 Cost table

MAC model: $\text{bank} + \text{merge} + \text{out} = c\,S + B\,S + \text{OUT}$, where $c$ is
MACs per pixel per channel for the bank, $S = 2{,}359{,}296$, $\text{OUT} = 75{,}497{,}472$
(the two $1\times1$ output projections), baseline $= 9.3275$ G. Validation against the gate's
own measurements: **predicted +5.868 % vs measured +5.87 %** ($k{=}7$, residual 1.80e-3 pp) and
**+13.153 % vs +13.15 %** ($k{=}11$, residual 2.87e-3 pp).

| option | bank MACs | $\Delta$ total | verdict vs +8.00 % gate budget |
|---|---:|---:|---|
| dense depthwise B=4 k=7 *(arms as run)* | 462.4 M | **+5.868 %** | inside |
| dense depthwise B=4 k=11 *(records prefer)* | 1141.9 M | **+13.153 %** | **over** |
| dense depthwise B=4 k=3 | 84.9 M | +1.821 % | inside |
| 3x3 dilated d=5 (support 11) B=4 | 84.9 M | +1.821 % | inside but **aliased** (§3.4) |
| cascade 5 x 3x3 (support 11) B=4 | 424.7 M | +5.463 % | inside, but no exact init (§3.4) |
| rank-1 separable B=4 k=11 | 207.6 M | +3.136 % | inside, **axis-aligned only** (3.2) |
| rank-2 separable B=4 k=7 | 264.2 M | +3.744 % | inside |
| **rank-2 separable B=4 k=11** | 415.2 M | **+5.362 %** | **inside — any orientation, exactly** |
| rank-2 separable B=4 k=15 | 566.2 M | +6.981 % | inside |
| rank-3 separable B=4 k=11 (adds DoG-2 atoms) | 622.9 M | +7.588 % | inside |
| rank-2 sep. B=4 k=11 + 3 quadrature partners, full res | 726.7 M | +8.701 % | over |
| rank-2 sep. B=4 k=7 + 3 quadrature partners, full res | 462.4 M | +5.868 % | inside |
| rank-2 sep. B=4 k=11 + 3 partners at 1/2 res | 493.1 M | +6.197 % | inside |
| **steerable 1+2 (13 ranks) + free complement, k=7** | 429.4 M | **+5.565 %** | **inside** |
| **steerable 1+2 (13 ranks) + free complement, k=9** | 552.1 M | **+6.880 %** | **inside** |
| steerable 1+2 (13 ranks) + free complement, k=11 | 674.8 M | +8.195 % | over (marginally) |
| ... + 3 Gabor quadrature pairs at 1/2 res, k=7 | 528.5 M | +6.627 % | inside |
| ... + 3 Gabor quadrature pairs at 1/2 res, k=9 | 679.5 M | +8.246 % | over (marginally) |

Two readings worth stating plainly.

* **The record's preferred $k{=}11$ is affordable — as a rank-2 separable bank.** Dense
  $k{=}11$ is +13.15 % and fails the budget; rank-2 separable $k{=}11$ is +5.36 %, *cheaper
  than the dense $k{=}7$ the arms actually ran*, and represents every oriented atom exactly.
  The +0.019 dB that $k{=}11$ was thought to buy over $k{=}7$ is inside the reproducibility
  floor either way, but the *cost* objection to $k{=}11$ dissolves.
* **Parameters are never the binding axis.** The bank's parameters are
  $72\,B\,k^2$ (dense) or $72\,B\,2rk$ (rank-$r$) across the two stages: 14,112 for dense
  $k{=}7$, 12,672 for rank-2 $k{=}11$, 16,848 for the steerable bank at $k{=}9$ — all far
  under the +2.00 % budget (332,648 params). Judge on MACs, as `reports/block_budget.md` says.

### 3.6 Merge is a proof obligation, not a deployment step

The export gate's check C5 requires the multi-branch bank to merge into **one** $k\times k$
depthwise conv with $\max|\text{diff}| < 10^{-5}$ at a boundary-dominated input. This is a
*soundness* requirement: it proves the bank is a linear map with $k\times k$ support and no
hidden nonlinearity. It is **not** a requirement to deploy the merged form — and deploying it
would throw away the entire saving, since one $11\times11$ conv costs 121 MACs where two
separable branches cost 44.

Both forms emit only `Conv`, so the **op-type DIFF against the baseline is zero either way**,
and `Conv` is not in `INT8_CAUTION`. So: **keep the bank factored at deploy; run the merge
only to discharge C5.**

Verified merge algebra (both of the gate's documented traps, at a boundary-dominated
$9\times9$ input):

| check | residual |
|---|---:|
| rank-2 separable, correct flip + $p_1{+}p_2$ then 0 padding | **7.11e-15** |
| overlapping $(3,5)\times(5,3)$ branch, same convention | **7.11e-15** |
| oriented atom run as 2 separable branches == dense $k{=}11$ conv | **1.07e-14** |
| TRAP a error: cross-correlation without the kernel flip | 1.181e+01 |
| TRAP b error: "same" padding at each step, overlapping factors | 1.122e+01 |

Note TRAP b is **silent** for a pure $(k,1)\times(1,k)$ branch (error exactly 0) and only
bites when the two factors overlap in the same axis — which is why the gate's reference stub
carries a $(3,k{-}2)\times(k{-}2,3)$ branch, and why a rank-$r$ bank built from
$(k,1)\times(1,k)$ pairs is the *easy* case for C5.

---

## 4. Symmetry breaking

### 4.1 Why the bug was fatal, stated as a proposition

**Proposition 4.1.** Let the block be $F(x;\theta)$ with $\theta = (g_1,\dots,g_B,\phi)$, and
suppose a band-index permutation $\pi$ acts on $\theta$ such that
$F(x;\pi\theta) = F(x;\theta)$ for all $x$ (the architecture is band-permutation-symmetric).
If the loss is likewise invariant, then $\nabla_\theta\mathcal{L}(\pi\theta) =
\pi\,\nabla_\theta\mathcal{L}(\theta)$. Hence the fixed-point set
$\{\theta : \pi\theta = \theta\}$ is invariant under any equivariant update rule (SGD, and Adam
with equal state initialisation). **Bands initialised identically can never separate.**

The observed escape route is that the squeeze/excite parameters $\phi$ are *randomly*
initialised, so $\pi$ is not an exact symmetry of $\theta^{(0)}$ — the symmetry is broken only
by gate noise, which carries no band prior. That is precisely the observed outcome: which
band becomes which is decided per seed, arbitrarily, giving cross-seed gain correlations of
+0.056 / -0.083 / -0.070 / +0.086.

### 4.2 The layout fix is necessary but not sufficient

Measured Gram spectra of the normalised kernels of one channel ($k{=}11$):

| bank | $\lambda_{\min}(G)$ | $\max_{b\ne b'}|G_{bb'}|$ | rank |
|---|---:|---:|---:|
| buggy layout: 4 identical copies of one filter | -1.23e-16 | 1.0000 | **1** |
| repo init as fixed: LP + DoG-1 at 0/60/120 deg | **7.77e-16** | 0.5000 | **3** |
| orders 1+2 steerable: LP + D1(0,90) + D2(0,60,120) | **3.24e-01** | 0.6308 | **6** |

The middle row is the point. By the steering identity

$$\text{DoG-1}(\theta) = \cos\theta\,\text{DoG-1}(0) + \sin\theta\,\text{DoG-1}(\pi/2)
\qquad\text{(residual } 4.44\text{e-}16)\tag{4.1}$$

*any* set of first-order oriented atoms spans a 2-dimensional space. Three of them at
0/60/120 deg are linearly **dependent**: band 3's response is a fixed linear combination of
bands 1 and 2's, for every input, forever. The layout fix restores four *distinct* filters
but not four *independent* ones.

The remedy follows from the same algebra. The $n$-th order directional derivative of an
isotropic Gaussian spans an $(n{+}1)$-dimensional steerable space; the order-2 basis steers as

$$\text{DoG-2}(\theta) = \sum_{j=1}^{3} \tfrac{1}{3}\big[1 + 2\cos 2(\theta-\theta_j)\big]\,
\text{DoG-2}(\theta_j), \quad \theta_j \in \{0, \tfrac{\pi}{3}, \tfrac{2\pi}{3}\}
\qquad\text{(residual } 3.55\text{e-}15)\tag{4.2}$$

So **orders 1 and 2 together give 5 linearly independent oriented atoms**, and — by (4.1) and
(4.2) — the bank represents *every* orientation exactly rather than sampling $B{-}1$ of them.
Ranks 2, 2, 3, 3, 3 = 13 separable terms (§3.5).

### 4.3 The three conditions an initialisation must satisfy

**(S1) Filter-side distinguishability.** For every channel $c$, with $G^{(c)}_{bb'} =
\langle g_{c,b}, g_{c,b'}\rangle / (\|g_{c,b}\|\|g_{c,b'}\|)$ over mean-removed kernels:

$$\lambda_{\min}\big(G^{(c)}\big) \;\ge\; \tau_G \qquad\text{and}\qquad
\max_{b\ne b'}\big|G^{(c)}_{bb'}\big| \;\le\; \mu .$$

**(S2) Separation in the statistic actually consumed.** S1 is not enough, because the gate
reads $P_b$, not $g_b$. From Plancherel,

$$\mathbb{E}[P_b(x)] \;=\; \frac{1}{(2\pi)^2}\int S_x(\omega)\,|\hat g_b(\omega)|^2\,d\omega
\;\;\xrightarrow[\ S_x \equiv \sigma^2\ ]{}\;\; \sigma^2\,\|g_b\|_2^2 \tag{4.3}$$

— for white $x$ the expected band power depends only on the **filter norm**, not its shape or
orientation. Verified to $4.16\text{e-}03$ over 200 white fields. Consequence, measured over
four $L_2$-matched orientations (uniform would be 0.25 each, mean of 40 fields):

| input | normalised band power | max/min |
|---|---|---:|
| white noise (isotropic) | 0.2497 0.2510 0.2503 0.2490 | **1.008** |
| $1/f^2$ field (isotropic) | 0.2443 0.2467 0.2557 0.2533 | 1.047 |
| rain streaks (anisotropic) | 0.3858 0.1603 0.1142 0.3397 | **3.379** |

**An $L_2$-matched oriented bank is indistinguishable in band power on any isotropic input.**
So S2 must be evaluated on the *rain* split, and passing it on denoise would be evidence that
the bank is not norm-matched — that part of its "separation" is filter norm rather than image
content. That is the same ordering the project measured: orientation worth +0.009 dB denoise,
+0.001 haze, and the entire geometry gain on derain.

**(S3) Gradient separability.** Over a batch of $N$ real crops, form the centred matrix
$\tilde P \in \mathbb{R}^{N\times B}$ of per-channel-normalised band statistics. Require
$\sigma_B(\tilde P)/\sigma_1(\tilde P) \ge \tau_\sigma$: if $\tilde P$ is rank-deficient, some
linear combination of the gains receives no gradient signal at all.

### 4.4 The unit test

Runnable before training, on a constructed block and one batch of real crops. Thresholds are
proposals, fixed here so they are pre-registered rather than chosen after the fact.

```
T1  for every channel c:  lambda_min(G^(c))            >= 0.05
T2  for every channel c:  max_{b != b'} |G^(c)_{bb'}|  <= 0.90
T3  on >= 32 RAIN crops at the block's own stage, with pi_i the per-channel
    band-power simplex of sample i:
        || mean_i pi_i - (1/B) 1 ||_inf                >= 0.05
T4  sigma_B(Pcentred) / sigma_1(Pcentred)              >= 0.02
T5  gate slopes s(1-s) at init:  mean >= 1e-2  and  5th percentile >= 1e-3
T6  CONTROL: T3 evaluated on the DENOISE split is NOT required to pass.
    If it does pass, the bank is not L2-matched -- re-normalise before
    interpreting any band preference (eq 4.3).
```

Current status, from the numbers above: the buggy bank fails T1 ($\lambda_{\min} \approx 0$)
and T2 ($\mu = 1.0$). **The bank as fixed still fails T1** ($\lambda_{\min} = 7.8\text{e-}16$).
The orders-1+2 steerable bank passes T1 ($0.324$) and T2 ($0.631$).

---

## 5. Retaining phase

### 5.1 What band power discards, exactly

$P_b(x) = \frac{1}{N^2}\sum_\omega |\hat g_b(\omega)|^2 |\hat X(\omega)|^2$ depends on
$\hat X$ only through $|\hat X|$. It is therefore *exactly* invariant under every all-pass
modulation $\hat X \mapsto e^{i\psi(\omega)}\hat X$, translation included.

Verified: a rain field and a phase-randomised surrogate with identical $|\hat X|$ (magnitude
preserved to 4.22e-16, surrogate real to 2.00e-15) give band powers agreeing to
$3.43\text{e-}16$:

| band | $P_b$(rain) | $P_b$(surrogate) | rel. diff |
|---|---:|---:|---:|
| low-pass | 8.779447e+00 | 8.779447e+00 | 2.02e-16 |
| oriented 0 deg | 7.478892e+00 | 7.478892e+00 | 1.19e-16 |
| oriented 59 deg | 2.146977e+00 | 2.146977e+00 | 2.07e-16 |
| oriented 119 deg | 5.177892e+00 | 5.177892e+00 | 3.43e-16 |

A rain streak and a random field with the same spectral envelope are *the same object* to
this block. That is the strongest single argument for the upgrade.

### 5.2 Quadrature: what is NPU-legal, and what is not

For a filter pair $(g^e, g^o)$ approximating a Hilbert pair — $\hat g^o \approx
-i\,\mathrm{sgn}(\omega\!\cdot\!u_\theta)\,\hat g^e$ — the local amplitude and phase are

$$A = \sqrt{(g^e{*}x)^2 + (g^o{*}x)^2}, \qquad
\varphi = \operatorname{atan2}(g^o{*}x,\; g^e{*}x).$$

* $A$: `Conv`, `Mul`, `Add`, `Sqrt`. `Sqrt` is available by the diff rule (the baseline
  already emits it from LayerNorm2d). **Legal.**
* $\varphi$: needs `Atan`/`Atan2`, which is in neither `ALLOWED` nor the verified-historical
  set, so it is UNKNOWN and the gate returns **FAIL**. **The explicit phase angle is not
  available and should not be designed around.**

**How good is a finite separable pair?** Measured envelope ripple over the carrier phase of a
matched sinusoid ($k{=}11$):

| pair | envelope ripple |
|---|---:|
| Gabor even (DC-removed) / Gabor odd, same $\sigma$ and $f_0$ | **0.068 %** |
| DoG-2 / DoG-1 | **85.9 %** |
| single filter, no partner | 155.2 % |

So the phase branch must use a **Gabor even/odd pair**, not the derivative pair. DoG-1 and
DoG-2 are not in quadrature — they have different radial tuning — and using them as if they
were would deliver an "envelope" that is 86 % carrier ripple. (This is why the classical
construction uses G2 with a *fitted* H2, not G1.) Rank cost: odd Gabor rank 2 exactly, even
Gabor with DC removed rank 2 to 1.58e-02 relative error (rank 3 exact).

### 5.3 The cheapest phase-sensitive statistic

$\operatorname{mean}[A^2] = P^e + P^o$ **exactly** (residual $8.15\text{e-}17$): the second
moment of the envelope *is* band power and adds nothing. Phase information lives in the
*distribution* of $A$, not its second moment. The cheapest scalar that reads it is the
energy-normalised first moment,

$$\boxed{\;\kappa_b \;=\; \frac{\operatorname{mean}[A_b]}{\sqrt{\operatorname{mean}[A_b^2]}}
\;\in\;(0,1]\;} \tag{5.1}$$

an $\ell_1/\ell_2$ sparsity ratio: low for sparse, phase-aligned structure (edges, lines,
streaks), high for dense random-phase fields. Measured at *identical* band power:

| field | $\kappa$ |
|---|---:|
| rain streaks | **0.69233** |
| phase-randomised surrogate | **0.87152** |
| gap | **+0.17920 (+25.9 %)** |

Ops: `Conv` x2, `Mul`, `Add`, `Sqrt`, `GlobalAveragePool`, one `Div` — no new op *types*
beyond what the baseline graph already emits.

### 5.4 Orientation without atan2 — and a correction

I expected structure-tensor coherence to be a phase statistic. **It is not.** With
$J = G_\rho * (\nabla_\theta x)(\nabla_\theta x)^\top$ and

$$\mathrm{coh} = \frac{\sqrt{(J_{11}-J_{22})^2 + 4J_{12}^2}}{J_{11}+J_{22}+\varepsilon}
= \frac{\lambda_1-\lambda_2}{\lambda_1+\lambda_2},$$

$J$ is *quadratic* in the signal, so like $P_b$ it is a second-moment statistic. Measured gap
under phase randomisation: **0.0048 (-0.6 %)** — essentially phase-blind. What it does
separate is **anisotropy**:

| field | coherence |
|---|---:|
| white noise (isotropic) | 0.53962 |
| $1/f^2$ field (isotropic) | 0.63684 |
| rain streaks (anisotropic) | 0.75815 |
| gap, rain vs $1/f^2$ | **0.12131** |

So $\kappa$ and coherence are **complementary**: $\kappa$ reads phase at fixed spectrum,
coherence reads anisotropy at fixed phase, and band power reads neither beyond the radial
envelope. Note also that $(J_{11}-J_{22},\,2J_{12})$ *are* the $(\cos 2\theta, \sin 2\theta)$
components of the orientation energy — the dominant-orientation *direction* is available as a
covariant 2-vector without ever forming the angle. Feed the 2-vector to the gate; never the
angle.

Ops for coherence: `Conv`, `Mul`, `Add`, `Sub`, `Sqrt`, `Div`, `AveragePool` — again no new
types.

### 5.5 What a real separable bank cannot represent about phase

A rank-1 kernel has $\arg\hat g(\omega) = \arg\hat p(\omega_1) + \arg\hat q(\omega_2)$:
**additively separable in the two frequency coordinates**. An oblique Hilbert partner needs
phase $\propto -\tfrac{\pi}{2}\mathrm{sgn}(\omega_1\cos\theta + \omega_2\sin\theta)$, a
function of a *linear combination*, which is not additively separable unless
$\theta \in \{0,\pi/2\}$. Consistent with (3.2). **Rank 1 cannot be a quadrature partner at an
oblique angle; rank 2 can** (the odd Gabor is exactly rank 2 at every angle).

---

## 6. Parameterising the coefficients

| # | parameterisation | params (2 stages) | MACs | effective DoF | differentiable | verdict |
|---|---|---:|---:|---|---|---|
| a | free per-band scalars $a_b$ | $B$ | 0 (folds into merge) | $B$, **input-independent** | yes | $\alpha = 0$: exactly absorbable into a static conv. **Not a contribution** |
| b | per-band per-channel $a_{b,c}$ | $72B$ | 0 (folds into merge) | $72B$, input-independent | yes | $\alpha = 0$. Same objection |
| c | predicted from band powers *(current)* | $2\,BC\,r$ per stage; ~2.6 k at $B{=}4$ | negligible ($1\times1$ on a $1\times1$ map) | $\le BC$, but bounded by what $P$ can see (§4.3 S2) | yes, but see §7 | adaptive; **blind to phase and to orientation on isotropic input** |
| d | learned coefficients over a fixed basis *(OrientedBasisBank)* | $B C n_{\text{atoms}}$; 576 at $B{=}4,C{=}48,n{=}3$ | unchanged (constant-folds at export) | $BCn$ | yes | orientation cannot drift; **still input-independent by itself** — it parameterises the *bank*, not the gain |
| e | per-pixel gains from $\kappa$ / coherence maps | 2-3 $1\times1$ convs | the partner bank (§3.5) | $O(HW)$ per band | yes | the only option that expresses adaptivity varying *across* an image, which is how rain varies |

**Options (a) and (b) are not capability, they are reparameterisation.** With input-independent
gains the whole block is a fixed linear map (§2.5), mergeable at export into a single static
convolution the surrounding network could have learned anyway. They are worth having as
*controls*, not as designs. Option (d) is orthogonal to (a)-(c),(e): it constrains the bank,
not the gate, and by §4.2 the right fixed basis is the orders-1+2 steerable one.

### 6.1 The condition that avoids a dead predictor

The prior failure: AdaIR builds its mask (`third_party/AdaIR/net/model.py:343-350`) as

```python
h_ = (h//n * threshold[i,0,:,:]).int()
mask[i, :, h//2-h_:h//2+h_, w//2-w_:w//2+w_] = 1
```

`threshold` reaches the graph **only** as an integer slice bound, so $\tau \mapsto M$ is
piecewise constant and `rate_conv` receives exactly zero gradient. Reproduced symbolically:

| feature $h$ | $\lfloor h/n\rfloor$ | distinct masks over $\tau\in[0,1]$ | steps where $M$ changes |
|---:|---:|---:|---:|
| 32 | 0 | 1 | 0 / 2000 |
| 64 | 0 | 1 | 0 / 2000 |
| 128 | 1 | 2 | 1 / 2000 |
| 256 | 2 | 3 | 2 / 2000 |
| 512 | 4 | 5 | 4 / 2000 |

$\max|\partial M/\partial\tau| = 0.0\text{e+}00$ at $h{=}64$ over 2000 steps. For comparison, the
soft separable mask $\sigma((\alpha-u)/\tau)$ has $\min_\alpha \sum_u |\partial M/\partial\alpha|
= 189.99$ — never zero.

Two conditions, and they are the same condition at different scales:

> **(D1) Multiplicative-path condition.** Every predictor output must reach the output through
> a path in which it *multiplies or adds to* a tensor, never one in which it only determines an
> index, a slice bound, or a shape. Formally: $\partial(\text{output})/\partial(\text{predictor})
> \ne 0$ on a set of positive measure.
>
> **(D2) Non-vanishing Jacobian in the realised operating regime.** D1 is not enough. A
> sigmoid fed 5.6 decades of unnormalised power satisfies D1 and is numerically dead:
> $\sigma'(z) = \sigma(1-\sigma) \le 4.5\times10^{-6}$ already at $|z| = 12.3$. Require
> $\mathbb{E}[\sigma'] \ge 10^{-2}$ and the 5th percentile $\ge 10^{-3}$ over a real batch at
> init (test T5).

**A block can be perfectly differentiable on paper and receive no usable gradient.** D2 is
what §7 is for.

---

## 7. Conditioning, and where normalisation is allowed to live

### 7.1 The merge-path / gain-path separation, stated

Write the block as

$$\hat x \;=\; \underbrace{\mathcal{M}\Big(\textstyle\sum_b a_b \odot (g_b * x)\Big)}
_{\text{merge path: LINEAR in } x \text{ for fixed } a}, \qquad
a \;=\; \underbrace{\Gamma\big(T(x)\big)}_{\text{gain path: arbitrary}} .$$

**Proposition 7.1.** For fixed $a$ the merge path is
$\hat x = \big(\sum_b a_b\, m_b\, W_{\text{out}}\, g_b\big) * x$ — a single linear operator with
$k\times k$ support. Hence the bank merges exactly into one depthwise `Conv`. Any function $N$
applied as $\mathcal{B}' = N\circ\mathcal{B}$ (between the branches and the sum) destroys that
linearity and voids C5. The same $N$ applied as $\Gamma' = \Gamma\circ N$ (on the statistic)
leaves $\mathcal{B}$ untouched.

**Therefore: every normalisation and every nonlinearity introduced in this section lives on the
gain path, and nothing may be inserted between the branches and the linear sum.** This is the
project's existing constraint, now with a reason attached rather than a convention.

Corollary for the phase branch: $A = \sqrt{a^2+b^2}$ *is* a nonlinearity, so the quadrature
partners are **gain-path filters** and sit outside the merge-path bank. C5 applies to the $B$
merge-path branches alone. Since the partners only feed a pooled statistic, they may also run
at half resolution for a quarter of the cost (`Resize` and `AveragePool` are both in
`ALLOWED`) — the two cheapest rows of §3.5.

### 7.2 Where the 5.4-5.9 decades come from

Attributed, each factor measured separately, using the repo's own $k{=}7$ init kernels:

| factor | decades |
|---|---:|
| (a) the bank's own $\|g_b\|_2^2$ spread at the repo init | **0.03** |
| (b) a $1/f^2$ spectrum seen through those four bands | **0.78** |
| (c) per-channel feature scale, at $\pm1.25$ decades of amplitude | **5.62** (total) |

**(a) is negligible and (b) is under one decade.** Neither the bank nor the spectrum can
produce 5.4-5.9. The dominant term is the spread of per-channel feature scale at an
un-normalised decoder stage, which enters $P$ as the **square** of the amplitude spread. (The
$\pm1.25$-decade figure is the value that *reproduces* the measured range, not a measurement
of our features — see §10.6.)

This kills the two normalisations one reaches for first:

| transform of the gain-path input | decades | mean $\sigma'$ | frac $\sigma' < 10^{-4}$ |
|---|---:|---:|---:|
| raw $P$ *(what the block feeds its sigmoid today)* | 5.62 | 3.25e-02 | 0.492 |
| $P/\|g_b\|_2^2$ (filter-norm; a free constant) | 5.61 | 9.77e-04 | 0.978 |
| $P/\operatorname{mean}_b P$ (per-channel simplex) | **0.94** | **2.08e-01** | **0.000** |
| $\sqrt{P}/\operatorname{mean}_b\sqrt{P}$ (per-channel RMS simplex) | **0.47** | **2.20e-01** | **0.000** |

* **Log-power is not available.** `Log` is in neither `ALLOWED` nor the verified-historical
  set, so it is UNKNOWN and the gate returns FAIL. Do not design around it.
* **Filter-norm (Parseval) normalisation is nearly free but nearly useless here** — 0.03
  decades. It is still worth doing, because by (4.3) it is what makes band powers *comparable*
  rather than filter-norm-ranked, but it does not fix conditioning. Note the tension it
  creates: an $L_2$-matched bank is exactly the one that is provably band-blind on isotropic
  input (§4.3 S2). Both facts are true; the resolution is that we care about the anisotropic
  case.
* **The right normalisation is taken within a channel, across bands:**
  $\;\pi_{b,c} = P_{b,c} / \operatorname{mean}_{b'} P_{b',c}$, optionally on $\sqrt{P}$. It is
  scale-free by construction, it is exactly the question the gate should be asking ("which band
  of *this* channel is hot"), and it costs one `ReduceMean` and one `Div`.

**Deployment consequence, stated honestly.** `ReduceMean`, `Div` and `Sqrt` are all in the
gate's `INT8_CAUTION` set, and the contract escalates on *any growth* in those counts. So the
normalisation and the phase branch make the verdict **CONDITIONAL, not PASS**, and require a
real Qualcomm AI Hub INT8 quantize -> compile -> profile job before training is cleared. The
band-geometry fix on its own (rank-$r$ separable bank, steerable init, complement band) adds
only `Conv` and `Sub` and is PASS-eligible. **These are two separately gateable changes and
should be gated separately.**

---

## 8. What the derivation actually recommends

Assembled from the results above, not chosen and then justified:

**Merge path** (linear, C5-mergeable, `Conv` + `Sub` only, zero op-type diff):

1. 5 learnable oriented atoms initialised on the orders-1+2 steerable basis —
   $D_1(0), D_1(\tfrac{\pi}{2}), D_2(0), D_2(\tfrac{\pi}{3}), D_2(\tfrac{2\pi}{3})$ — run as
   $2{+}2{+}3{+}3{+}3 = 13$ separable $(k{\times}1)(1{\times}k)$ branch pairs (§3.1, §4.2).
   $\lambda_{\min}(G) = 0.324$ at init, and by (4.1)-(4.2) every orientation is covered exactly.
2. Band 0 as the **complement**, $y_0 = x - \sum_{b\ge1} y_b$: exact partition of unity
   (residual 0.0e+00), one `Sub`, zero MACs (§2.4b).
3. Grouped $1\times1$ merge, then the output projection. Nothing between the branches and the
   sum (Prop. 7.1).
4. $k = 9$: **+6.88 % MACs**, inside the +8.00 % budget, with more support than the $k{=}7$ the
   arms ran and more bands. ($k{=}7$ is +5.57 % if headroom is wanted; dense $k{=}11$ at
   +13.15 % is not on the table and no longer needs to be.)

**Gain path** (nonlinear, outside the merge, `Sqrt`/`Div`/`ReduceMean` -> CONDITIONAL):

5. Statistic $\;\pi_{b,c} = \sqrt{P_{b,c}}\,/\operatorname{mean}_{b'}\sqrt{P_{b',c}}$ (§7.2).
6. Optional, and the actual novelty: 3 Gabor even/odd quadrature pairs at half resolution
   feeding $\kappa$ (5.1) and the orientation 2-vector $(J_{11}-J_{22},\,2J_{12})$; +1.06 pp on
   top at $k{=}7$ (§3.5).
7. Per-pixel gains for the oriented bands only (option e, §6) — rain varies across an image,
   haze does not.

**Gate the two halves separately.** Predicted verdicts: merge-path change **PASS**-eligible
(zero new op types, +6.88 % MACs; bank +16,848 params = +0.10 %); gain-path change **CONDITIONAL** by the
contract's own wording. Run `scripts/block_export_gate.py` to confirm — these are predictions
from the op tables, not measurements.

---

## 9. A measurable prediction, checkable before training

### 9.1 The data-processing bound (no training, ~minutes)

$a$ is a deterministic function of $T(x)$, so the block's *adaptive* behaviour is bounded by
what $T$ separates. For two conditions $c_1, c_2$ define

$$d(T) \;=\; \frac{\big\|\mathbb{E}[T\mid c_1] - \mathbb{E}[T\mid c_2]\big\|_2}
{\sqrt{\tfrac{1}{2}\big(\operatorname{tr}\Sigma_1 + \operatorname{tr}\Sigma_2\big)}} .$$

If $d(T)\approx 0$ then $\tilde a \approx 0$ and $\alpha \to 0$ by (2.2): the block degenerates
to a static convolution *whatever it is trained on*. Run the frozen bank over rain / clean /
noise / haze crops **at the block's own decoder stages** and tabulate $d$ for
$T \in \{P,\ \pi,\ \kappa,\ \text{coherence}\}$.

**Pre-registered prediction, from §4.3 and §5:**

* $d(\pi)$ on rain-vs-clean $>$ $d(\pi)$ on noise-vs-clean, by (4.3), and $d(\pi)$ on
  noise-vs-clean is near zero for an $L_2$-matched bank.
* $d(\kappa) > d(\pi)$ on rain-vs-clean, because rain is phase-coherent line structure and
  $\pi$ is exactly phase-blind (residual 3.43e-16).
* $d(\text{coherence})$ on rain-vs-clean is large, but $d(\text{coherence})$ between rain and a
  phase-randomised rain surrogate is $\approx 0$ (measured 0.0048 on synthetic).

If the first of these fails on real decoder features, the geometry argument does not transfer
from synthetic streaks to our features and the design should be reconsidered before an arm is
spent.

### 9.2 The init unit test

Exactly T1-T6 of §4.4. It is cheap, deterministic, and would have caught both the layout bug
(T1 fails, $\lambda_{\min} \approx 0$; T2 fails, $\mu = 1$) **and** the residual rank deficiency
that the layout fix leaves behind (T1 still fails, $\lambda_{\min} = 7.8\text{e-}16$).

### 9.3 The training-time prediction, and its bar

Aim at **derain only**. The oracle linear frequency filter is worth +0.87 dB derain and
+0.68 dB dehaze; cross-seed bands are $\pm0.378$ derain and $\pm1.301$ dehaze. **Dehaze is
unmeasurable in principle on this protocol** — the band exceeds the ceiling. Denoise carries
+0.009 dB of orientation value and is unmeasurable for this specific mechanism.

Use a **paired same-seed** design (candidate vs its control, same seed, same iteration): the
project has established that same-seed training is bitwise reproducible, so the run-to-run
component of a paired difference is zero and the relevant floor is the within-window
checkpoint wobble (derain 0.108 at 51k-69k, 0.160 at 21k-33k), **not** the $\pm0.378$
cross-seed band.

Pre-registered bar, fixed before any run:

* **PASS:** paired derain delta $\ge +0.25$ dB, sustained over $\ge 5$ consecutive late-window
  checkpoints. That is 2.3x the late-window floor and 29 % of the oracle ceiling.
* **NULL:** $|{\Delta}| < 0.108$ dB — inside the reproducibility floor, report as no effect.
* **Denoise and dehaze are pre-registered as UNREADABLE** for this mechanism and must not be
  quoted either way.
* Report $\alpha$ (2.2) alongside the PSNR. A PASS with $\alpha < 0.05$ means the gain came
  from a better static filter, not from adaptivity, and should be described that way.

---

## 10. What does NOT follow

1. **No PSNR is predicted.** Everything above removes defects and buys representational
   capacity within a budget. The oracle bounds *any* linear frequency filter at +0.87 dB
   derain; nothing here beats an oracle.
2. **Cheaper MACs are not cheaper latency.** A factored bank raises node count and memory
   traffic; `reports/block_budget.md` already warns that our graph is bandwidth-bound and that
   MACs *understate* cost. A 2.75x MAC saving from factorisation could be a latency *loss* on
   an NPU. The AI Hub INT8 profile is the arbiter, as it is for every number in §3.5.
3. **Rank-2 exactness is a property of Gaussian-envelope steerable atoms, not of learned
   filters.** Left free, a $k\times k$ kernel drifts to full rank; a rank-2 parameterisation is
   then a genuine *restriction* whose price is the Eckart-Young tail. Whether that restriction
   helps or hurts accuracy is a hypothesis (the same one `OrientedBasisBank` embodies), not a
   theorem.
4. **$\kappa$ is proven phase-sensitive, not proven useful.** The 25.9 % separation is on a
   synthetic streak field against its own phase-randomised surrogate. It shows a band-power
   gate *cannot see* what $\kappa$ sees. It is not evidence about derain PSNR.
5. **Coherence is not a phase statistic.** Measured gap under phase randomisation: 0.6 %. Do
   not describe it as phase-aware; it is an anisotropy statistic. (I expected otherwise; the
   measurement corrected it.)
6. **The decade attribution in §7.2 assumes a per-channel amplitude spread.** $\pm1.25$ decades
   is the value that reproduces the measured 5.4-5.9, not a measurement of our decoder
   features. Measure the real per-channel RMS spread before quoting the attribution as fact.
   The *conclusion* — that within-channel normalisation is the effective one — survives any
   attribution in which the channel term dominates, which (a) 0.03 and (b) 0.78 decades make
   very likely.
7. **Nothing here helps dehaze,** and no dehaze number from this block should be quoted.
8. **The gate verdicts in §8 are predictions from the op tables, not gate runs.** In
   particular the CONDITIONAL for the gain path follows from `INT8_CAUTION` growth by the
   contract's own wording; run `scripts/block_export_gate.py` before treating it as settled.
9. **PU does not make the block measurable.** It makes the identity *reachable*, which is a
   stability property. Measurability is a separate problem, handled by $\alpha$ (2.2) and the
   pre-registered bar, not by the bank.
10. **§4 is an initialisation result.** Training can still drive the atoms into a degenerate
    configuration; T1-T6 are init-time checks. A train-time rank monitor would be a different
    instrument and is not derived here.
11. **The synthetic rain field is not rain.** It is an impulse process convolved with an
    oriented line PSF — anisotropic and phase-coherent by construction. It establishes the
    *mechanism*; §9.1 is the step that tests whether real decoder features behave the same way.

---

## Appendix: verification residuals

`scripts/band_math_verify.py`, float64, numpy 2.4.6, seed 20260907, ~20 s on CPU.

| section | claim | residual |
|---|---|---:|
| V1 | $\max\|\sum_b g_b - \delta\|$ (telescoping, kernel domain) | 6.9389e-18 |
| V1 | $\max\|\sum_b (g_b * x) - x\|$ (signal domain) | 1.3323e-15 |
| V2 | telescoping bank: $\max_\omega\|\sum_b \hat g_b - 1\|$ | 5.5518e-16 |
| V2 | telescoping bank: $\max_\omega\|\sum_b \|\hat g_b\|^2 - 1\|$ | **1.4533e+00** (EP fails) |
| V2 | ideal brick-wall bank: PU / EP | 0.0e+00 / 0.0e+00 |
| V2 | $\max$ over 2e5 simplex draws of $(\sum p^2 - \max p)$, $\le 0$ | 0.0000e+00 |
| V3 | $\max\|\text{out}(a{=}1) - x\|$ (identity reachable) | 1.3323e-15 |
| V3 | $\max\|\text{out}(a) - x - \sum_b(a_b{-}1)y_b\|$ | 1.3323e-15 |
| V4 | DoG-1 analytic rank-2 factorisation (3.1) | 4.4409e-16 |
| V4 | rank-2 residual of DoG-1 (SVD) | 1.1421e-16 |
| V4 | rank-3 residual of DoG-2 (SVD) | 1.2311e-16 |
| V4 | rank-1 residual of DoG-1 $= \min(\|\sin\theta\|,\|\cos\theta\|)$ (3.2) | 1.1102e-16 |
| V5 | separable frequency mask $=$ separable spatial conv | 1.3323e-15 |
| V6 | Plancherel band power $=$ conv $\to$ square $\to$ GAP | 2.4937e-16 |
| V7 | phase-randomised surrogate is real / $\|\hat X\|$ preserved | 2.0011e-15 / 4.2205e-16 |
| V7 | max rel. change of $P_b$ under phase randomisation | **3.4307e-16** |
| V7 | $\kappa$ gap, rain vs phase-randomised (measured) | 1.7920e-01 |
| V7 | coherence gap, rain vs phase-randomised (measured) | 4.7738e-03 |
| V7 | coherence gap, rain vs $1/f^2$ isotropic (measured) | 1.2131e-01 |
| V8 | $\mathbb{E}[P_b]$ vs $\sigma^2\|g_b\|^2$, 200 white fields | 4.1572e-03 |
| V8 | orientation separation, white noise (measured, max/min$-1$) | 8.2945e-03 |
| V8 | orientation separation, rain streaks (measured, max/min$-1$) | 2.3789e+00 |
| V9 | $\operatorname{mean}[A^2] = P^e + P^o$ | 8.1513e-17 |
| V10 | $\hat g_{\text{dilated}}(\omega) = \hat g(d\omega)$, $d{=}5$ | 4.8747e-16 |
| V12 | AdaIR mask at $h{=}64$: $\max\|\partial M/\partial\tau\|$ | **0.0000e+00** |
| V12 | soft mask: $\min_\alpha \sum_u\|\partial M/\partial\alpha\|$ (measured) | 1.8999e+02 |
| V13 | predicted vs gate-measured MAC delta, dense $k{=}7$ | 1.7966e-03 pp |
| V13 | predicted vs gate-measured MAC delta, dense $k{=}11$ | 2.8697e-03 pp |
| V14 | rank-2 separable, correct flip + $p_1{+}p_2$ padding | 7.1054e-15 |
| V14 | overlapping $(3,5)\times(5,3)$ branch, same convention | 7.1054e-15 |
| V14 | TRAP a error (no kernel flip, measured) | 1.1810e+01 |
| V14 | TRAP b error (same-pad each step, measured) | 1.1217e+01 |
| V14 | rank-2 SVD factorisation of the oriented atom | 8.8818e-16 |
| V14 | oriented atom as 2 separable branches $=$ dense $k{=}11$ | 1.0658e-14 |
| V15 | DoG-1 steering identity (4.1) | 4.4409e-16 |
| V15 | DoG-2 steering identity (4.2) | 3.5527e-15 |
| V15 | $\lambda_{\min}$ of the FIXED repo init Gram (measured) | **7.7716e-16** |
| V15 | $\lambda_{\min}$ of the orders-1+2 steerable Gram (measured) | 3.2411e-01 |
| V15 | complement construction $\sum_b g_b = \delta$ | 0.0000e+00 |
| V15 | band 0 as $x - \sum_b y_b$ (signal domain) | 5.6843e-14 |
