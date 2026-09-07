# Removing degradation bands SEQUENTIALLY: what a cascade can and cannot buy

Derivation, not a survey. Companion to `cvpr2027/theory/band_decomposition.md`, which derives
the *one-shot* block (bank geometry, rank, phase, conditioning). This document asks the
separate question: **does it help to remove the bands one after another instead of all at
once?**

Every identity below is verified numerically in float64 by `scripts/sequential_band_verify.py`
(sections W1-W13; ~5 s on CPU, starts nothing). Residuals are quoted inline. **An identity
claimed but unverified is not used.**

**Two companion documents, written the same day, to be read with this one.**
`cvpr2027/evidence/cascade_order.md` is the *empirical* probe of the same proposal (728
image-conditions, oracle band gains); `cvpr2027/lit/sequential_band_removal.md` is the
literature survey. This document is the derivation. Where the probe and this derivation touch
they agree, and 2.3, 5.4 and 8 say exactly where and why.

Written 2026-09-08. No file under `src/` was modified and no training run was started.

Reproduce:

```
ssh minura@192.248.10.68
cd /home/minura/fyp-adair-distill
/home/minura/venvs/sots-audit/bin/python scripts/sequential_band_verify.py
```

---

## 0. TL;DR

The proposal is a cascade: stage 1 removes band 1, stage 2 operates on stage 1's output for
band 2, and so on. Five results, in the order that decides the design.

**1. The gate on the whole idea passes, but narrowly, and not for the stated reason.** A
cascade of linear stages is *one* convolution (residual **2.66e-15**), so at fixed gains it is
a linear filter and inherits the oracle ceiling of **+0.87 dB derain / +0.68 dB dehaze**
unchanged. Worse, for the *ideal disjoint* bank the cascade is not merely bounded by the
one-shot block — it **is** the one-shot block, exactly and gain-for-gain (residual **0.0e+00**,
W3). For a real overlapping bank the two differ only by cross terms, and re-fitting the
one-shot's gains recovers the cascade's effective filter to a mean relative residual of
**3.66e-03** (max 1.62e-02, W4). **The linear expressivity gained by sequencing is under half
a percent of the filter response.**

**2. Symmetry breaking — the motivation the project cares most about — mostly FAILS.**
Convolution commutes, so a *linear* cascade is exactly invariant to stage order (**1.78e-15**,
W1) and retains the full $B!$ permutation symmetry that produced our $\pm0.42$ dB coin flip.
Staging breaks the symmetry only through the gate, at **second order in the gain scale**
(fitted log-log slope **2.0086**, W6), measuring **1.63e-04** relative at a gain scale of 0.32
and **6.20e-07** at 0.02. The one genuine qualitative win: with parameters *tied* across
stages the one-shot's two gradients are **identical to 0.0e+00** — the tied subspace is
invariant, exactly Proposition 4.1 of the sibling document — while the cascade's split by
**1.69e-05 / 2.68e-04 / 1.66e-03** at gain scales 0.05 / 0.20 / 0.50. The cascade *can*
escape the degenerate subspace; the one-shot provably cannot. But the escape rate is
$O(\alpha^2)$, and **distinct initialisation breaks the same symmetry outright, at zero cost,
in either architecture.** Sequencing is a weak substitute for the sibling document's T1/T2.

**3. The real argument is conditioning, and it is Gauss-Seidel.** Estimating $B$ band gains
simultaneously from the raw input is a **Jacobi** sweep; estimating them sequentially, each
from the partially cleaned signal, is a **Gauss-Seidel** sweep. Young's theorem then applies
exactly: for a consistently ordered leakage matrix $\rho_{\text{GS}} = \rho_{\text{J}}^2$
(residual **1.11e-16**, W7; measured 0.5195 vs $0.7208^2$). In the estimation model of §4 the
best sequential sweep leaves **41.0 %** of the error the simultaneous sweep leaves, in the
signal-limited regime. **This, not sequencing per se, is the entire case for the design.**

**4. Order.** The exchange argument gives an index $\psi(w) = w/(\sigma^2+w)^2$, processed
ascending, which is **non-monotone in band mass with a maximum at $w = \sigma^2$**. Hence
there is no universal answer: **dominant-first when the gate's decisions are signal-limited
($w_b \gg \sigma^2$; brute-force agreement 100 %), weakest-first when they are noise-limited
($w_b \ll \sigma^2$; 100 %)**. With our measured derain shares (55.1 % / 20.1 % / 15.5 % /
7.9 % / 1.3 % / 0.1 %) the signal-limited order is bin **1, 0, 2, 3, 4, 5** — the dominant band
first, which is *nearly* but not exactly low-to-high. Measured leakage asymmetry of the k=11
bank is **40.3x**, against the **138.9x** an order flip would need at $\sigma^2 = 0.05$: the
order stands. And the stakes are modest — worst order vs best is **1.74x** at low noise but
**1.12x** at $\sigma^2 = 0.05$ and **1.005x** at $\sigma^2 = 1$.

**5. Cost: the bank is free, the *stages* are not.** $B$ stages of one band cost exactly the
same bank MACs as one stage of $B$ bands (both $Bk^2S$). The entire excess is the per-stage
fixed overhead: $(B-1)\times$ **0.809 pp** of baseline MACs if each stage carries its own
$1\times1$ projections (residual **8.88e-16** against the closed form). So against the
**+8.00 %** gate budget: **at most 3 stages** at dense $k{=}7$, **4 stages** with a rank-2
separable $k{=}11$ bank, and **unlimited** if the projections are shared. Factorisation pays
for the staging.

**And the warning.** Per-stage errors compose **multiplicatively** in a cascade and
**additively** in the one-shot. At $B{=}6$ and 20 % per-stage error the cascade's total is
**1.986** against the one-shot's **1.200**. The sequential statistic must cut per-stage error
by $\eta^\ast = $ **29.8 %** merely to break even (§6). **Few stages, or none.**

**Agreement with the measurement.** `cvpr2027/evidence/cascade_order.md` measured the oracle
version of this proposal on 728 image-conditions and found the bands exactly separable
(MSE-drop ratio **1.000000 +/- 1.6e-07**, greedy re-optimisation drift <= **1.2e-06**). That is
the empirical face of Proposition 2.5, and the two results have the same cause. §5.4 shows that
the probe's measured stage orders, on all three tasks, are the **signal-limited branch of the
$\psi$-rule derived here** -- including the case where low-to-high *loses*.

**What does not follow: §10.** In particular this derivation predicts no PSNR, and it does not
raise the oracle ceiling by a single dB.

---

## 1. Setup and notation

Notation follows the sibling document. One decoder stage carries
$x \in \mathbb{R}^{C\times H\times W}$; $g_b \in \mathbb{R}^{k\times k}$ are $B$ depthwise band
kernels; $\hat g(\omega)$ is the DTFT; $\delta$ is the Kronecker delta;
$S = \sum_s C_sH_sW_s = 2{,}359{,}296$ over the two decoder stages the block occupies;
baseline 9.3275 G MACs.

**The one-shot block (what we have).** All bands are computed from the same input, gated in
parallel, and summed:

$$F_{\text{par}}(x) \;=\; x + \mathcal{M}\Big(\sum_{b=1}^{B} a_b \odot (g_b * x)\Big),
\qquad a = \Gamma\big(T(x)\big). \tag{1.1}$$

**The cascade (what is proposed).** $x_0 = x$, and for $k = 1,\dots,B$

$$x_k \;=\; S_k(x_{k-1}) \;=\; x_{k-1} + m_k \odot a_k\,(g_k * x_{k-1}),
\qquad a_k = \Gamma_k\big(T_k(x_{k-1})\big), \tag{1.2}$$

output $F_{\text{seq}}(x) = x_B$. Each stage is residual (§7 shows it must be), carries one
band, and reads its own statistic **from its own input** — which for $k \ge 2$ is a processed
signal. That last clause is the whole proposal; everything else is bookkeeping.

Three facts inherited from the sibling document and used without re-derivation:
band power $P_b(x) = \operatorname{mean}[(g_b*x)^2]$ is exact (1.97e-16) but phase-blind;
a separable frequency mask equals a separable spatial convolution (5.551e-16); oriented atoms
are exactly rank 2 (1.14e-16), so a separable bank costs $2rk$ instead of $k^2$.

---

## 2. The linear-cascade collapse

This section is the gate on the idea. It is deliberately placed first.

### 2.1 The collapse, stated

**Proposition 2.1 (collapse).** Suppose every stage gain $a_k$ is held fixed (independent of
the input) and every merge $m_k$ is linear. Then each $S_k$ is the LTI operator with kernel
$h_k = \delta + a_k m_k g_k$, and

$$F_{\text{seq}}(x) \;=\; (h_B * \cdots * h_1) * x \;=\; H * x,
\qquad \hat H(\omega) \;=\; \prod_{k=1}^{B}\big(1 + a_k \hat g_k(\omega)\big). \tag{2.1}$$

*Proof.* Composition of LTI operators is LTI with the convolution of the kernels; the DTFT
turns convolution into a product. $\square$

Verified (W1): the sequential application equals convolution with the composed kernel to
**2.66e-15**, and (2.1)'s frequency form to **2.26e-15**. The composed support is
$B(k-1)+1 = 25$ for $B{=}4$, $k{=}7$.

**Corollary 2.2 (the ceiling is untouched).** For every input $x$, $F_{\text{seq}}(x)$ is
$H*x$ for some kernel $H$. Any bound that holds over *all* linear filters therefore holds for
the cascade, for every $B$, every bank, and every order. Our measured oracle over the linear
frequency-reweighting family is **+0.87 dB derain / +0.68 dB dehaze**. The cascade does not
move it.

**Corollary 2.3 (radial closure, exact).** If every $\hat g_k$ is a function of $|\omega|$
alone, so is $\prod_k (1 + a_k\hat g_k)$. Verified: the iso-$|\omega|$ defect of a product of
exactly radial responses is **5.84e-16**, against **3.81e-01** when one stage is oriented (W5).
So a **radial** cascade lives inside exactly the radial-gain family the +0.87/+0.68 oracle
already bounds — whatever $B$, whatever the order. *(Caveat, measured: a **sampled** $k{=}11$
"isotropic" bank is not exactly radial anyway — defect **1.48e-01** — but its one-shot sum has
the same defect, **1.84e-01**, from the same cause. This is a finite-support artefact, not a
difference between the two architectures.)*

### 2.2 The collapse is into a *strict* subset

The converse of Proposition 2.1 fails, and this matters: sequencing does not merely fail to
add linear expressivity, at matched support it **removes** it.

**Proposition 2.4.** $\{h_2 * h_1 : h_1, h_2 \in \mathbb{R}^{3\times3}\}$ is the image of a
polynomial map from $\mathbb{R}^{18}$, so it is an algebraic variety of dimension at most
$9+9-1 = 17$ inside $\mathbb{R}^{5\times5} = \mathbb{R}^{25}$: a set of **measure zero**.
(2-D polynomials do not factor; the fundamental theorem of algebra is 1-D only.)

Verified (W2): the best relative residual fitting a random $5\times5$ kernel as a product of
two $3\times3$s, over 120 restarts of exact alternating least squares, is **2.21e-01** —
22 % of the kernel's norm is simply unreachable. Control: a kernel that *is* such a product
fits to **4.67e-10**.

### 2.3 For an ideal bank the cascade IS the one-shot block

**Proposition 2.5.** If the bank is an ideal disjoint partition — $\hat g_b = \mathbb{1}_{B_b}$
with $B_b$ disjoint and covering — then $\hat g_b \hat g_{b'} = 0$ for $b \ne b'$ and
$\hat g_b^2 = \hat g_b$, so

$$\prod_{b}\big(1 + a_b\hat g_b\big) \;=\; 1 + \sum_b a_b \hat g_b .\tag{2.2}$$

The cascade and the one-shot block are the **same function of the same gains**, and the order
is irrelevant. Verified to **0.0e+00**, and order-invariance over 20 random permutations to
**0.0e+00** (W3).

This is the sharpest statement in the document. **To the exact extent that the bank is a clean
decomposition, sequencing is a no-op.** Any benefit lives entirely in the bank's *imperfection*
— its overlap — which is the subject of §4.

**This is the theory of a measured null.** `cvpr2027/evidence/cascade_order.md` §2 measured the
same thing on real images with disjoint radial bands: the individual MSE reductions sum to the
joint reduction with ratio **1.000000 +/- 1.6e-07** over 728 image-conditions, and re-optimising
each remaining band's gain against the current reconstruction at every stage drifts by at most
**1.2e-06**. Proposition 2.5 says that null is structural rather than a property of that
dataset; conversely the probe shows it survives the clipping and uint8 rounding that (2.2) does
not model. **Neither result should be re-measured hopefully on other data.**

### 2.4 How much does the overlap actually buy?

For the real (finite-support, telescoping, PU) bank, (2.2) fails and the difference is the
cross terms $\sum_{j<k} a_ja_k \hat g_j\hat g_k + \dots$. Measured over 200 random gain draws
in $\pm0.6$ (W4):

| quantity | mean | max |
|---|---:|---:|
| relative cross-term excess $\|\prod - \text{sum}\|$ | 2.76e-02 | 8.52e-02 |
| **relative residual of the best one-shot *re-fit* of a cascade's effective filter** | **3.66e-03** | **1.62e-02** |

The second row is the honest measure of expressivity gained: allow the one-shot block to
re-choose its $B$ gains, and it reproduces the cascade's effective filter to 0.4 % of the
response. The excess is second order in the gain scale — 2.25e-04, 9.92e-04, 3.11e-03,
1.42e-02 at scales 0.05, 0.10, 0.20, 0.40, i.e. an 8x scale increase giving a 63x excess
increase, $8^2 = 64$.

**The one linear advantage that is real: effective support per MAC.** $B$ stages of $k\times k$
cost $Bk^2$ MACs per pixel per channel and reach support $B(k-1)+1$: at $B{=}4$, $k{=}7$ that
is support 25 for 196 MACs, where a dense $25\times25$ one-shot filter costs 625. This is the
"cascade 5 x 3x3 (support 11)" row of the sibling document's §3.5 cost table, and its objection
stands: by Proposition 2.4 the reachable set is a measure-zero subvariety, and the composed
bank has no exact partition-of-unity or band structure at init.

### 2.5 The dichotomy, stated sharply

Because §2.1-2.4 fix the linear case completely, any benefit of sequencing must come from
exactly one of two places:

> **(a) NONLINEARITY between stages.** $a_k = \Gamma_k(T_k(x_{k-1}))$ with $x_{k-1}$ a
> *processed* signal. The one-shot block's $B$ decisions are all functions of the raw input —
> it is an **open-loop** estimator. The cascade's stage $k$ decides after seeing the effect of
> stages $1..k{-}1$ — a **sequential/greedy** estimator. This is the content of §4.
>
> **(b) OPTIMISATION at fixed capacity.** The same function class reached by a better-behaved
> loss surface: symmetry (§3), gradient flow (§7), conditioning of the gate input (§5.3).

**Nothing else is available.** Any design proposed under this heading must point at (a) or (b)
and say which. A cascade whose stages are linear, or whose bands are disjoint, is Proposition
2.5 and should not be built.

---

## 3. Symmetry breaking: mostly a false hope

The project's strongest empirical motivation is the $B!$ degeneracy: our one-shot bands were
exchangeable, two seeds landed on uncorrelated assignments (gain correlations +0.056, -0.083,
-0.070, +0.086), and the arm was a $\pm0.42$ dB coin flip with a two-seed mean of -0.0001.
Does a cascade with per-stage band assignment remove it?

### 3.1 Staging alone removes nothing

**Proposition 3.1.** Let $\pi \in S_B$ relabel which stage holds which band, giving
$F^\pi = S_{\pi(B)}\circ\cdots\circ S_{\pi(1)}$. Then $F^\pi = F$ for all $x$ **iff the stages
commute pairwise**. For fixed-gain linear stages, convolution is commutative, so *every*
$\pi$ is an exact symmetry: **a linear cascade retains the full $S_B$ symmetry of order $B!$,
undiminished.**

Verified: order-invariance of a linear cascade to **1.78e-15** (W1), and the pairwise
commutator $\|S_1S_2x - S_2S_1x\|/\|x\| =$ **2.33e-16** (W6).

This is the same dichotomy as §2.5, arriving from the other side: **sequencing per se does not
break the permutation symmetry, because composition of linear maps is commutative.**

### 3.2 The gate breaks it, at second order

With data-dependent gains the stages stop commuting. Expanding $S_k = I + \alpha_k G_k + O(\alpha^2)$,

$$S_j \circ S_k \;=\; I + \alpha_jG_j + \alpha_kG_k + \alpha_j\alpha_k G_jG_k + O(\alpha^3),$$

and the first-order terms are symmetric in $(j,k)$. **The commutator is $O(\alpha^2)$.**
Measured (W6), fitted log-log slope **2.0086** against the predicted 2:

| gain scale $\alpha$ | 0.02 | 0.04 | 0.08 | 0.16 | 0.32 |
|---|---:|---:|---:|---:|---:|
| relative $\|[S_j,S_k]\|$ | 6.20e-07 | 2.48e-06 | 9.97e-06 | 4.01e-05 | 1.63e-04 |

Our blocks initialise near $\alpha \to 0$ (that is what makes the identity reachable). **In
exactly the regime where the block is safe at init, the symmetry breaking is $10^{-6}$.**

### 3.3 What the cascade *does* strictly buy: the tied subspace stops being invariant

Proposition 4.1 of the sibling document says that if bands are initialised identically, an
equivariant update rule can never separate them: the tied set is invariant. That proposition
is about *parallel* branches. Depth changes it, because two stages with identical parameters
sit at different depths, see different inputs, and receive different gradients.

**Proposition 3.2.** Let $\theta_1 = \theta_2 = \theta$ be tied stage parameters. For the
parallel block (1.1), $\partial\mathcal{L}/\partial\theta_1 =
\partial\mathcal{L}/\partial\theta_2$ identically. For the cascade (1.2) they differ, because
stage 2's input is $x_1 = x + O(\alpha)$ and stage 1's gradient is filtered by stage 2's
Jacobian.

Verified by central finite differences in float64 (W6):

| gain scale | one-shot, relative $|\partial_1 - \partial_2|$ | cascade, relative split |
|---|---:|---:|
| 0.05 | **0.0e+00** | 1.69e-05 |
| 0.20 | 1.07e-09 | 2.68e-04 |
| 0.50 | **0.0e+00** | 1.66e-03 |

The one-shot's zeros are exact, not small: the degeneracy is a *structural* invariance.
The cascade's are nonzero: the degeneracy is genuinely lifted. **But it is lifted at a rate
$O(\alpha^2)$, so escaping the tied subspace by gradient descent alone would be slow, and the
per-seed assignment is decided by whatever noise dominates that $10^{-5}$ signal — which is
precisely the failure mode we measured.**

### 3.4 Therefore

**The cure for the $B!$ coin flip is distinct initialisation, not sequencing.** T1-T3 of the
sibling document's §4.4 (Gram $\lambda_{\min} \ge 0.05$, $\mu \le 0.90$, separation in the
statistic actually consumed) break the symmetry outright and at zero cost, in the parallel
block or the cascade. A cascade *additionally* removes the exact invariance, which is worth
having as insurance; it is not a substitute. Any proposal that offers sequencing *as* the
symmetry fix should be rejected on Proposition 3.1.

### 3.5 The checkable criterion (unit test SEQ-T)

Runnable on a constructed block and one batch of real crops, before training. Thresholds are
proposals, fixed here so they are pre-registered rather than chosen after the fact.

```
SEQ-T1  worst-case pairwise commutator, over stages j != k, on >= 32 real crops:
            min_{j<k} || S_j(S_k(x)) - S_k(S_j(x)) || / ||x||    >= 1e-4
        If this is ~0, the architecture is STILL degenerate under stage
        permutation: it is Proposition 3.1 and the B! coin flip is unresolved.
SEQ-T2  per-stage kernel Gram (mean-removed, L2-normalised), across STAGES:
            lambda_min(G) >= 0.05      (sibling T1, now over stages)
SEQ-T3      max_{b != b'} |G_bb'| <= 0.90                (sibling T2)
SEQ-T4  stage-ORDER sensitivity: ||F(x) - F^pi(x)|| / ||x|| >= 1e-4 for a
        random permutation pi. Below float tolerance => degenerate.
SEQ-T5  gain scale at init: the commutator is O(alpha^2), so report alpha and
        the commutator TOGETHER. A pass at alpha = 0.3 that would fail at the
        block's actual init gain is not a pass.
SEQ-T6  CONTROL: SEQ-T1 must FAIL when the gate is disabled (constant gains).
        If it passes with gains frozen, the measurement is picking up numerical
        noise, not symmetry breaking.
```

Run on four constructed cascades (W13), the test discriminates as intended:

| case | T1 commutator | T2 $\lambda_{\min}$ | T3 $\mu$ | T4 order | verdict |
|---|---:|---:|---:|---:|---|
| A  5 identical stage kernels (the layout bug, staged) | 0.0e+00 | -3.02e-16 | 1.000 | 0.0e+00 | **FAIL** |
| B  telescoping bank, LINEAR stages | 9.62e-17 | 2.42e-02 | 0.899 | 0.0e+00 | **FAIL** |
| C  telescoping bank, gated, $\alpha = 0.02$ | 1.09e-07 | 2.42e-02 | 0.899 | 1.02e-05 | **FAIL** |
| D  telescoping bank, gated, $\alpha = 0.30$ | 2.54e-05 | 2.42e-02 | 0.899 | 2.34e-03 | **FAIL** |
| E  **steerable orders 1+2 bank, gated, $\alpha = 0.30$** | **1.23e-03** | **2.34e-01** | **0.699** | **6.28e-02** | **PASS** |

Case B is Proposition 3.1 caught by the test. Case C is §3.2 caught by the test — *a cascade
at a realistic init gain fails*. Only the sibling document's recommended bank (five
independent steerable atoms) passes, and it passes for reasons that have nothing to do with
sequencing.

---

## 4. Error propagation, conditioning, and the Gauss-Seidel argument

This is where the case for the cascade actually lives.

### 4.1 The estimation model

Write the per-band error masses $w_b \ge 0$ (our measured shares). Stage $b$ must estimate its
gain from a pooled statistic that is contaminated by the bands not yet removed, through the
bank's spectral **leakage matrix** $L_{bb'} \in [0,1]$ = the fraction of $|\hat g_b|^2$ energy
lying in band $b'$'s dominance region. The effective noise level at stage $b$ is

$$c_b \;=\; \sigma^2 + \sum_{j \,\in\, \text{unprocessed}} L_{bj}\,w_j , \qquad
\text{SNR}_b = w_b / c_b , \tag{4.1}$$

with $\sigma^2$ the irreducible statistic noise (finite pooling window, feature noise,
sigmoid quantisation). The MMSE shrinkage gain is $\rho_b = \text{SNR}_b/(1+\text{SNR}_b)$,
leaving residual $w_b(1-\rho_b) = w_bc_b/(c_b+w_b)$.

**Simultaneous (one-shot):** every band is estimated with *all others still present*, so
$c_b^{\text{par}} = \sigma^2 + \sum_{j\ne b}L_{bj}w_j$ for every $b$.
**Sequential (cascade):** the sum in (4.1) shrinks as the sweep proceeds — stage $B$ sees only
$\sigma^2$.

This is not an analogy. It is literally **Jacobi vs Gauss-Seidel**: the one-shot updates every
coordinate from the *old* iterate, the cascade from the *current* one.

### 4.2 Young's theorem applies exactly

**Proposition 4.1.** Let $M = D + L + U$ be the leakage matrix, SPD with unit diagonal and
consistently ordered (a tridiagonal $M$ — only adjacent bands overlap — is consistently
ordered). Then $\rho_{\text{GS}} = \rho_{\text{J}}^2$: **one sequential sweep does the work of
two simultaneous ones.**

Verified (W7): $|\rho_{\text{GS}} - \rho_{\text{J}}^2| =$ **1.11e-16**, with
$\rho_{\text{J}} = 0.7208$ and $\rho_{\text{GS}} = 0.5195$.

Measured directly in the model of §4.1, over all $6!$ orders with our measured derain shares
(W9):

| $\sigma^2$ | best sequential / simultaneous | worst sequential / simultaneous |
|---|---:|---:|
| 1e-3 (signal-limited) | **0.410** | 0.713 |
| 0.05 | 0.725 | 0.815 |
| 1.0 (noise-limited) | 0.990 | 0.995 |

**The sequential sweep is worth a lot when the gate's decisions are signal-limited and nothing
at all when they are noise-limited.** Measuring which regime our decoder features are in is
therefore the single highest-value pre-training experiment; §9.1 makes it concrete.

### 4.3 The condition under which the cascade is better conditioned

The benefit above is **monotone increasing in the leakage $L$** — with $L = 0$ the sums in
(4.1) vanish, sequential equals simultaneous, and we are back to Proposition 2.5. So:

> **The cascade helps exactly to the degree that the bands overlap.**

That is an uncomfortable place to stand, because the sibling document's whole §2 is about
building a bank whose bands are a clean partition. The two design pressures are in direct
opposition, and the resolution is quantitative, not rhetorical: the measured leakage of the
$k{=}11$ telescoping bank is **54.7 % of each filter's energy outside its own dominance
region** (in-band fraction 0.453, W8). That is very far from disjoint, so the Gauss-Seidel
term is live for the bank we actually have.

### 4.4 Error composition: the cascade's downside, derived

Let stage $k$ leave relative error $e_k$ on its own band and, through (4.1), pass it into every
later stage's statistic.

**Linear (residual) part.** Residual after the sweep is $r_B = \prod_k (I - E_k)\,r_0$, so
$\|r_B\| \le \prod_k \|I - E_k\| \, \|r_0\|$. Errors compose **multiplicatively**, against the
one-shot's $\|I - \sum_k E_k\|$, which composes **additively**. Concretely, with equal
per-stage relative error $e$ and $B{=}6$ (W10):

| per-stage error $e$ | cascade $\;(1+e)^B - 1$ | one-shot $\;Be$ | excess |
|---|---:|---:|---:|
| 0.05 | 0.3401 | 0.3000 | +0.0401 |
| 0.10 | 0.7716 | 0.6000 | +0.1716 |
| 0.20 | 1.9860 | 1.2000 | +0.7860 |
| 0.30 | 3.8268 | 1.8000 | +2.0268 |

The excess is exactly $\binom{B}{2}e^2$ to second order (residuals 2.01e-16, 3.38e-03,
1.40e-02, 7.56e-02 at $B = 2,3,4,6$, $e=0.15$).

**The break-even condition.** Let the sequential statistic cut each per-stage error by a
fraction $\eta$. The cascade beats the one-shot iff $(1 + (1-\eta)e)^B - 1 < Be$, i.e.
$\eta > \eta^\ast$ with (W10, $B{=}6$):

| $e$ | 0.05 | 0.10 | 0.20 | 0.30 |
|---|---:|---:|---:|---:|
| $\eta^\ast$ | **0.106** | **0.185** | **0.298** | **0.376** |

To first order $\eta^\ast \approx (B-1)e/2$ (residual 1.90e-02 at $e = 0.05$; the approximation
degrades badly above $e \approx 0.1$ — residual 0.374 at $e = 0.30$ — so use the table).

**This is the honest bar.** The Gauss-Seidel gain of §4.2 must deliver a *29.8 %* reduction in
per-stage error, at $B{=}6$ and 20 % per-stage error, just to break even against a parallel
block. It plausibly does so in the signal-limited regime (0.410 in the table of §4.2) and
certainly does not in the noise-limited one (0.990).

### 4.5 When staging HURTS — the explicit list

1. **Over-correction anywhere.** If any stage has $\|I - E_k\| > 1$, its excess is amplified by
   every downstream stage. The one-shot has no such path.
2. **Noise-limited gates.** §4.2: the entire benefit is 1.0 % at $\sigma^2 = 1$, while the
   error-composition penalty of §4.4 is unchanged. **Staging is then strictly worse.**
3. **Too many stages.** The penalty grows as $\binom{B}{2}e^2$ while the Gauss-Seidel benefit
   saturates. §6 gives the budget-side version of the same conclusion.
4. **Coupled decisions.** The one-shot's $B$ gate decisions are conditionally independent given
   $x$; the cascade's are a chain. One wrong early decision changes every later statistic. The
   amplification factor is $\prod_k (1 + \text{Lip}(\Gamma_k)\text{Lip}(T_k)\|g_k\|)$, which is
   why steep gates are more dangerous in a cascade than in a parallel block.
5. **Near-disjoint bands.** Proposition 2.5: all cost, no benefit.

---

## 5. Optimal order

### 5.1 The conditioning argument gives NO preference

**Proposition 5.1.** For a consistently ordered leakage matrix (adjacent-band overlap only,
i.e. tridiagonal), $\rho_{\text{GS}}$ is independent of the ordering.

Verified (W7): $\rho_{\text{GS}}$ under order reversal changes by **0.0e+00**; over 200 random
permutations the spread is **2.11e-15**. Even for a *dense* random SPD leakage matrix the
spread over 200 orders is **1.94e-08**.

So low-to-high vs high-to-low **cannot** be decided by the spectral-radius/conditioning
argument. It must be decided by the estimation model of §4.1, where the order changes *which
contaminants are still present* when each decision is made.

### 5.2 The exchange rule

Consider two adjacent stages $j$ then $k$ versus $k$ then $j$; only those two terms change.
The residual contribution of a band processed at noise level $c$ is
$\phi(w,c) = wc/(c+w)$, with $\partial\phi/\partial c = w^2/(c+w)^2$. Order $(j,k)$ is better iff

$$L_{jk}\,w_k \cdot \frac{w_j^2}{(\sigma^2+w_j)^2} \;<\; L_{kj}\,w_j \cdot
\frac{w_k^2}{(\sigma^2+w_k)^2} , \tag{5.1}$$

to first order in the contamination increment. Dividing by $w_jw_k$, with **symmetric leakage**
this reduces to an index rule: process ascending in

$$\boxed{\;\psi(w) \;=\; \frac{w}{(\sigma^2+w)^2}\;} \tag{5.2}$$

$\psi$ is **not monotone**. It increases for $w < \sigma^2$ and decreases for $w > \sigma^2$,
peaking exactly at $w = \sigma^2$. Hence:

* **Signal-limited regime** ($w_b \gg \sigma^2$ for all bands): $\psi \approx 1/w$ is
  decreasing, so ascending $\psi$ = **descending mass**: *remove the dominant band first.*
  This is greedy matching pursuit, and it is the regime in which removing the 55.1 % band first
  also rescues the gate's dynamic range (§5.3).
* **Noise-limited regime** ($w_b \ll \sigma^2$): $\psi \approx w/\sigma^4$ is increasing, so
  ascending $\psi$ = **ascending mass**: *remove the weakest band first.* The dominant band is
  estimated well regardless of what else is present, so it should be spent last, when it is
  the only thing left; the weak bands are the ones whose estimates the cleaning actually
  rescues.

Verified by brute force over all $6! = 720$ orders with our measured derain shares, 100 random
symmetric leakage matrices each (W9):

| regime | prediction | agreement |
|---|---|---:|
| $\sigma^2 \ll w$ | dominant-first, bins **1, 0, 2, 3, 4, 5** | **100 %** |
| $\sigma^2 \gg w$ | weakest-first, bins **5, 4, 3, 2, 0, 1** | **100 %** |

**Honest limitation.** At *intermediate* $\sigma^2$ the first-order exchange argument is not
exact — the contamination increment $L_{jk}w_k$ is not small against $\sigma^2 + w_j$ — and the
$\psi$-sort is exactly optimal in 0-4 % of draws. Its *cost*, however, is negligible: the
$\psi$-sort's residual is within **0.15 % / 0.43 % / 0.64 % / 0.61 % / 0.00 %** of the
brute-force optimum at $\sigma^2 = 10^{-3}, 10^{-2}, 0.05, 0.2, 1$. **Use the rule; do not
claim it is optimal.**

Two further caveats. With **asymmetric** leakage, (5.1) does not reduce to a per-band index and
is a Smith-rule-type criterion that can be non-transitive — there may be no consistent total
order. And the stakes shrink fast with noise: worst-order vs best-order residual is **1.74x**
at $\sigma^2 = 10^{-3}$, **1.12x** at 0.05, **1.005x** at 1.

### 5.3 Which regime are we in, and does leakage overturn it?

Our measured derain gap by radial band, lowest to highest, is
**20.1 % / 55.1 % / 15.5 % / 7.9 % / 1.3 % / 0.1 %** — 75.2 % in the two lowest bands. That
distribution is exactly the awkward case: it **straddles** $\sigma^2$ for any plausible
$\sigma^2$ (at $\sigma^2 = 0.05$, four of six bands are above the floor; at $\sigma^2 = 0.2$,
two). So the optimal order is **not monotone in frequency at all** — it is $\psi$-sorted, and
the top bands (1.3 %, 0.1 %) may belong at either end depending on $\sigma^2$.

For the two bands that hold 75 % of the recoverable dB, the signal-limited branch is almost
certainly right, giving **bin 1 (55.1 %) first, then bin 0 (20.1 %)** — i.e. **low-to-high,
but with the second bin before the first.** Could leakage asymmetry overturn that? (5.1) says
a flip needs $L_{jk}/L_{kj}$ above **7.6e+04** at $\sigma^2 = 10^{-3}$, **138.9** at
$\sigma^2 = 0.05$, and only **2.40** at $\sigma^2 = 1$. The measured maximum asymmetry of the
$k{=}11$ telescoping bank is **40.3x** (W8). **So in the signal-limited regime the ordering is
robust to our bank's real leakage; in the noise-limited regime it is not — but there the whole
mechanism is worth 1 %.**

**The secondary argument for dominant-first, and its assumption.** The sibling document's §7.2
shows the gate input spans 5.4-5.9 decades and that the fix is the within-channel simplex
$\pi_{b,c} = P_{b,c}/\operatorname{mean}_{b'}P_{b',c}$. If one band holds 55 % of the power,
the remaining bands sit near 0.1 of the mean and their gate slopes $s(1-s)$ are small.
Removing the dominant band first re-normalises the simplex and lifts every later band into the
sigmoid's responsive range. **This argument assumes the gate reads a normalised, relative
statistic** (which the sibling document recommends and the current block does not do). With raw
$P$ it does not apply.

**The argument for high-to-low, and its assumption.** Removing high-frequency error first
"denoises" the low-band estimate. Formally this is the $L_{\text{low},\text{high}}$ entry of
(5.1): it wins only if broadband high-frequency degradation leaks into the low bands' pooled
statistics far more than the converse. **Assumption: $L_{\text{low},\text{high}}\,w_{\text{high}}
\gg L_{\text{high},\text{low}}\,w_{\text{low}}$.** With $w_{\text{high}} = 0.001$ against
$w_{\text{low}} = 0.551$ this needs a leakage ratio above 550 before the mass ratio alone is
overcome — an order of magnitude beyond the measured 40.3. **On our data, high-to-low loses.**

### 5.4 Cross-check against the measured orders

`cvpr2027/evidence/cascade_order.md` §3-§4 measured greedy stage orders using **oracle** band
gains. An oracle gain carries no estimation noise, so that probe is exactly the
$\sigma^2 \to 0$ limit of (4.1) — the **signal-limited branch** of §5.2, where the $\psi$-rule
reduces to descending band mass. Prediction and measurement can therefore be compared directly:

| task | measured degradation mass (peak band) | $\psi$-rule at $\sigma^2\!\to\!0$ | measured greedy order | first stage agrees |
|---|---|---|---|---|
| dehaze | b0, 98.4 % | b0 first | b0 -> b1 -> ... | **424/424 images** |
| derain | b0, 62.7 % | b0 first | b0 -> b1 -> ... | **92/100 images** |
| denoise $\sigma$50 | **b3, 29.9 %** | **b3 first** | **b3 -> b4 -> b2 -> ...** | **68/68 images** |

**The denoise row is the one that matters.** White noise is flat per frequency, so the radial
band shares follow annulus *area* and peak in the middle, at b3 — not at either end. The
$\psi$-rule's signal-limited branch therefore predicts mid-out, and the probe measures mid-out:
it finds low-to-high is the **worst** of the three orders tested on denoise, losing by 1.21 dB
at $k{=}2$ and 2.35 dB at $k{=}3$ ($\sigma$25), while low-to-high wins decisively on derain and
dehaze.

That is this derivation's central ordering claim confirmed on data it was not fitted to:
**"low bands first" is not a principle — it is what descending-mass happens to give on derain
and dehaze.** Generalising it to the all-in-one setting orders the denoise stages backwards.
§5.2's non-monotone index is the reason, and it also predicts the failure mode the probe could
not see: at large $\sigma^2$ the order inverts again, to weakest-first.

**Two things the probe does NOT settle**, because an oracle gain is noiseless:

* The Gauss-Seidel mechanism of §4 is *entirely* an estimation-noise effect. With oracle gains
  there is by construction nothing for a cleaner statistic to improve, so the probe can neither
  rule it in nor out. §9.1 P1/P2 remains the test.
* The probe uses **disjoint radial bands on the image**. The block's bank is a finite-support,
  overlapping bank on **features**, with 54.7 % out-of-band energy (W8), so Proposition 2.5 does
  not apply to it exactly. §2.4 measures the resulting slack at 0.4 % of the filter response.

**Neither caveat is an argument for building the cascade.** They bound how far the probe's null
can be narrowed, and the answer is: by under one percent of the filter response, times whatever
the estimation-noise term turns out to be worth.

---

## 6. How many stages

### 6.1 The bank cost is invariant to the split

$B$ stages of one band each and one stage of $B$ bands both convolve the same tensor with $B$
kernels: both cost $Bk^2$ MACs per pixel per channel, i.e. $Bk^2S$ over the two stages. The
"a cascade multiplies per-stage cost by $B$" worry is therefore **not about the bank**. It is
about the per-stage *fixed* overhead: the $1\times1$ input/output projections, the merge, and
the gate.

Using the sibling document's validated MAC model (bank $+$ merge $+$ out $= cS + n_mS +
n_{\text{proj}}\cdot\text{OUT}$, $\text{OUT} = 75{,}497{,}472$), re-validated here against its
two measured anchors: predicted vs measured **+5.87 pp** at $k{=}7$ (residual **1.80e-03**) and
**+13.15 pp** at $k{=}11$ (residual **2.87e-03**) (W12).

**Proposition 6.1.** $\Delta\text{MAC}_{\text{cascade}} - \Delta\text{MAC}_{\text{one-shot}} =
(B-1)\cdot\text{OUT}/\text{baseline}$ when each stage carries its own projection pair.
Verified to **8.88e-16**. The per-stage overhead is **0.809 pp** of baseline MACs.

### 6.2 The table

| option | $\Delta$ total | vs +8.00 % budget |
|---|---:|---|
| one-shot, $B{=}4$ bands, dense $k{=}7$ *(arms as run)* | **+5.868 %** | inside |
| cascade, 4 stages x 1 band, $k{=}7$, **shared** projections | **+5.868 %** | inside *(identical, by 6.1)* |
| cascade, 2 stages, $k{=}7$, own projections | +4.148 % | inside |
| cascade, 3 stages, $k{=}7$, own projections | **+6.222 %** | inside |
| cascade, 4 stages, $k{=}7$, own projections | +8.296 % | **OVER** |
| cascade, 6 stages, $k{=}7$, own projections | +12.445 % | **OVER** |
| cascade, 2 stages, rank-2 separable $k{=}11$, own projections | +3.895 % | inside |
| cascade, 3 stages, rank-2 separable $k{=}11$, own projections | +5.843 % | inside |
| **cascade, 4 stages, rank-2 separable $k{=}11$, own projections** | **+7.791 %** | **inside** |
| cascade, 6 stages, rank-2 separable $k{=}11$, own projections | +11.686 % | **OVER** |

**Conclusions, in the order they bind.**

* **Share the projections and the staging is free.** A cascade with one input projection, $B$
  gated depthwise stages, and one output projection costs *exactly* what the one-shot block
  costs. This is the design to build if a cascade is built at all.
* With per-stage projections: **max 3 stages** at dense $k{=}7$, **max 4** with a rank-2
  separable $k{=}11$ bank (W12). Factorisation (2.75x cheaper bank at $k{=}11$, sibling §3.2)
  is what pays for the staging overhead.
* Parameters never bind: the sibling document's $72Bk^2$ (dense) or $72B\cdot2rk$ (rank-$r$)
  accounting puts every option far under the +2.00 % / 332,648-parameter budget.
* §4.4 independently caps $B$: the error-composition penalty is $\binom{B}{2}e^2$, so
  $B \in \{2,3\}$ is where the trade is plausible. **The budget and the error analysis agree.**

### 6.3 Latency, stated as a risk not a claim

MACs are not latency. A cascade is a **serial dependency chain**: stage $k$ cannot begin until
stage $k-1$ retires, where the one-shot block's $B$ branches are independent and schedulable in
parallel. `reports/block_budget.md` already warns our graph is bandwidth-bound and that MACs
understate cost. **A cost-neutral cascade could still be a latency regression, and only a
Qualcomm AI Hub INT8 quantize -> compile -> profile job can say.** No measurement is offered
here.

---

## 7. Residual stages and gradient flow

### 7.1 The stages must be residual — this is not a heuristic

**Proposition 7.1.** A cascade of *non-residual* band-pass stages, $x_k = g_k * x_{k-1}$, has
composed response $\prod_k \hat g_k$, which is supported on $\bigcap_k \text{supp}(\hat g_k)$.
For a disjoint bank that intersection is **empty**: the operator, and hence every gradient
through it, is **identically zero**.

Verified: composed response of a disjoint 6-band non-residual cascade is **0.0e+00**; for the
overlapping $k{=}7$ telescoping bank it is **6.11e-03**, a ~160x attenuation, not zero but
dying geometrically in $B$ (W11).

With residual stages, $\partial x_B/\partial x_0 = \prod_k (I + J_k)$, giving
$\|\prod_k (I+J_k)\| \le \prod_k(1 + \|J_k\|)$ — verified to hold (measured 1.1665 against the
bound 1.4224). At zero gain the cascade is **exactly** the identity (residual **0.0e+00**), so
the block is safe at init at any depth. Measured mean downstream attenuation on each stage's
gradient is 1.033 / 1.016 / 1.005 / 1.000 for stages 1-4: **no vanishing, no explosion.**

### 7.2 A consequence for PU

The sibling document needs partition of unity so that unit gains reproduce the input and the
identity is reachable. **A residual cascade gets that for free** — $\alpha_k = 0$ gives the
identity regardless of what $g_k$ is — so the PU/EP tension of its §2.3 is relaxed. This is a
genuine, if minor, structural advantage of staging, and it is an argument from (b) in the
dichotomy, not (a).

### 7.3 The tension, stated

Gradient flow is healthiest when later stages are near-identity on band $k$, i.e. when the
bands are **near-disjoint**. The Gauss-Seidel benefit of §4 requires the bands to **overlap**.
Both effects are monotone in the same quantity $L$, in opposite directions. There is no regime
where both are maximised; the design must pick a point and the measurement of §9.1 says where.

---

## 8. What the derivation recommends

Assembled from the results above, not chosen and then justified. **The recommendation is
conditional and the condition is measurable before training.**

**IF** §9.1 shows the gate's band decisions are signal-limited on real decoder features
($d(\pi)$ separation large, per-band SNR above the pooled-statistic noise floor), **THEN** a
cascade is worth one arm, in this exact form:

* **2 or 3 stages, not 6.** §4.4 ($\binom{B}{2}e^2$) and §6.2 (budget) agree independently.
* **Shared input/output projections**, one per block, not per stage. Cost then equals the
  one-shot block's exactly (Proposition 6.1) and the comparison is clean.
* **Residual stages** (Proposition 7.1), initialised at $\alpha = 0$ so the block starts at the
  identity.
* **Distinct per-stage kernels from the sibling document's steerable orders-1+2 set** — this,
  not the sequencing, is what breaks the $B!$ degeneracy (§3.4), and it is the only
  configuration that passes SEQ-T (case E).
* **Dominant-band first**: bin 1 (55.1 %) then bin 0 (20.1 %), then ascending frequency
  (§5.3) — under the signal-limited assumption, which §9.1 is testing anyway.
* **Within-channel simplex normalisation on each stage's statistic** (sibling §7.2), without
  which the dominant-first argument's second leg does not apply.

**The empirical prior is now against the IF.** `cvpr2027/evidence/cascade_order.md` closes the
linear case on measured data and, more damagingly for the whole direction, shows the available
headroom is mostly **not band-shaped**: a per-patch spatial gain with *no* frequency
decomposition captures 10.32 of 11.80 dB of dehaze headroom and 2.24 of 3.48 dB on derain. It
also finds no common stage count (dehaze 1, derain 2-3, denoise 6), which by itself rules out a
fixed-depth cascade shared across the three degradations — the all-in-one setting this project
targets. Its recommendation is to build spatial conditioning instead. **Nothing in this
derivation contradicts that, and §9.1 should be read as the cheap test that would have to
overturn it before an arm is spent.**

**ELSE** (noise-limited): do not build it. §4.2 says the mechanism is worth 1 %, §4.4 says the
error-composition penalty is unchanged, and the arm should go to the sibling document's
band-geometry fix instead.

**NPU legality.** A fixed, unrolled cascade emits only `Conv`, `Add`, `Mul`, `Sigmoid`,
`ReduceMean` (plus `Div`/`Sqrt` if the simplex normalisation is used) — every one already in
`ALLOWED` or already emitted by the baseline, so the **op-type DIFF is zero**. A
**data-dependent stage count is forbidden** and is not proposed. But the `INT8_CAUTION` counts
(`ReduceMean`, `Div`, `Sqrt`) grow by a factor of $B$ rather than staying flat, and the
contract escalates on any growth: the verdict is **CONDITIONAL, not PASS**, and more strongly
so than for the one-shot block. Run `scripts/block_export_gate.py` before treating this as
settled. Note also that Proposition 2.1 means the *merge* proof obligation C5 applies per
stage, and is trivially satisfiable per stage.

---

## 9. A measurable prediction, checkable before training

### 9.1 The regime test — this decides everything (no training, ~minutes)

Everything in §4-§5 turns on whether the gate's per-band decisions are signal- or
noise-limited. Run the frozen bank over rain / clean crops **at the block's own decoder
stages** and measure, for each band $b$:

1. $w_b$: the band's share of the student-minus-teacher error power
   (`scripts/error_spectrum.py` already computes this; the derain numbers used here are its
   output).
2. $\sigma^2_b$: the sampling variance of the pooled statistic $\pi_b$ across crops of the same
   condition — the noise floor of the decision.
3. The **sequential** separation: recompute $d(\pi)$ (sibling §9.1) for band $k$ **after**
   applying the oracle removal of the earlier bands, and compare to $d(\pi)$ on the raw input.

**Pre-registered predictions:**

* **P1.** $d(\pi)$ for band $k$ measured after removing bands $1..k{-}1$ is **larger** than
  $d(\pi)$ measured on the raw input, for at least 3 of the 6 bands. *This is the entire
  mechanism (a) of §2.5.* If it fails, the cascade has no non-optimisation benefit and should
  not be built.
* **P2.** $w_b > \sigma^2_b$ for the two dominant bands (signal-limited), which selects
  dominant-first ordering by §5.2. If instead $w_b < \sigma^2_b$ throughout, §4.2 says the
  mechanism is worth ~1 % and the arm should be cancelled.
* **P3.** The measured leakage asymmetry stays below the flip threshold of §5.3 (138.9 at
  $\sigma^2 = 0.05$); our synthetic bank measures 40.3.

### 9.2 The init unit test

SEQ-T1-T6 of §3.5, plus the sibling document's T1-T6. Cheap, deterministic, and it rejects
three of the four cascades one would naively construct (W13).

### 9.3 The training-time prediction, and its bar

Aim at **derain only**, for the reasons the sibling document gives: the oracle is +0.87 dB
derain / +0.68 dB dehaze against cross-seed bands of $\pm0.378$ / $\pm1.301$, so **dehaze is
unmeasurable in principle** and denoise carries +0.009 dB of orientation value.

Use a **paired same-seed** design (cascade vs the *one-shot block with the same bank, same
seed, same iteration* — not against the plain student, or the comparison confounds the block
with the sequencing). The relevant floor is the within-window checkpoint wobble: derain
**0.108** at 51k-69k, **0.160** at 21k-33k.

Pre-registered bar, fixed before any run:

* **PASS:** paired derain delta $\ge +0.25$ dB against the *matched one-shot block*, sustained
  over $\ge 5$ consecutive late-window checkpoints. That is 2.3x the late-window floor and
  29 % of the oracle ceiling.
* **NULL:** $|\Delta| < 0.108$ dB — inside the reproducibility floor, report as no effect.
* **Denoise and dehaze are pre-registered as UNREADABLE** for this mechanism.
* Report the per-stage gain scales $\alpha_k$ alongside the PSNR. A PASS with all
  $\alpha_k < 0.05$ means §3.2's commutator was $\sim10^{-6}$ and the gain came from a better
  static filter, not from sequencing; it must be described that way.
* **Report the ablation that isolates the claim:** the same architecture with the stage order
  *reversed*. §5.2 predicts a measurable but small degradation (worst/best 1.12x at
  $\sigma^2 = 0.05$); if reversing the order changes nothing, the benefit was not sequential.

---

## 10. What does NOT follow

1. **No PSNR is predicted.** Corollary 2.2: the oracle bounds *any* linear frequency filter at
   +0.87 dB derain, and a cascade is a linear filter at fixed gains. Nothing here beats an
   oracle, and nothing here raises the ceiling.
2. **Sequencing is not a symmetry fix.** Proposition 3.1 is exact: a linear cascade keeps the
   full $B!$ symmetry. The $10^{-5}$ gradient split of §3.3 is a real but weak effect. Do not
   present the cascade as the cure for the $\pm0.42$ dB coin flip; distinct initialisation is.
3. **The Gauss-Seidel result is a theorem about the estimation model of §4.1, not about our
   network.** It assumes a linear leakage model, MMSE shrinkage gains, and one sweep. Whether a
   trained SE gate behaves like an MMSE estimator is an assumption, not a measurement.
4. **$\rho_{\text{GS}} = \rho_{\text{J}}^2$ requires consistent ordering.** It is exact for
   adjacent-band-only (tridiagonal) leakage. Our measured leakage matrix (W8) is *not*
   tridiagonal — it has 54.7 % out-of-band energy spread widely — so the factor-of-two claim is
   indicative, not exact, for our bank.
5. **The order rule (5.2) is first order in the contamination increment**, is exactly optimal
   only in the two pure regimes, and can be non-transitive under asymmetric leakage. Its
   *practical* cost is under 0.7 % of the optimum, which is why it is still recommended.
6. **The band shares are from `scripts/error_spectrum.py` on radial bins**, so they are
   orientation-blind by construction. Rain's per-image variation is largely in *orientation*
   (sibling §4.3 S2: an $L_2$-matched oriented bank separates 3.379x on rain and 1.008x on
   white noise). A radial ordering may therefore be optimising the wrong axis, and §5 should be
   re-derived on oriented bins before the order is treated as settled.
7. **$\sigma^2$ is not measured.** Every regime conclusion in §4.2 and §5.2 is conditional on
   it. §9.1 P2 is the measurement; until it is run, "dominant-first" is a conditional
   recommendation, not a result.
8. **Cheaper MACs are not cheaper latency, and a cascade is worse on this axis than a parallel
   block** because the stages are serially dependent (§6.3). Untested.
9. **The +8.00 % budget rows in §6.2 are model predictions**, validated against two measured
   anchors (residuals 1.80e-03 and 2.87e-03 pp) but not against a built cascade.
10. **The error-composition model of §4.4 assumes equal per-stage relative error** and
    independence of the $e_k$. Correlated stage errors (the same misestimated feature scale
    driving several gates) would compose worse than the table shows, not better.
11. **The gate verdicts in §8 are predictions from the op tables, not gate runs.** In
    particular the $B$-fold `INT8_CAUTION` growth follows from the contract's wording; run
    `scripts/block_export_gate.py` before treating it as settled.
12. **Nothing here helps dehaze**, and no dehaze number from this block should be quoted.
13. **The +0.87 / +0.68 dB oracle is the model-output-side figure**, measured on top of a model
    output. `cvpr2027/evidence/cascade_order.md` §5 measures a different, input-side band oracle
    (+1.330 derain, +2.366 dehaze, +5.771 denoise $\sigma$25) and correctly warns that the two
    must not be quoted against each other. Corollary 2.2 uses the model-output-side number,
    which is the one that bounds a block sitting inside the student.
14. **§5.4's agreement with the probe is a consistency check, not independent confirmation.**
    Greedy-by-MSE-drop and the $\psi$-rule's $\sigma^2\to0$ branch are the same sort key, so
    they had to agree. What the probe adds is that the sort is *stable per image*
    (424/424, 92/100, 68/68), and that the mid-out denoise case occurs in practice.

---

## Appendix: verification residuals

`scripts/sequential_band_verify.py`, float64, numpy 2.4.6, seed 20260908, ~5 s on CPU.

| section | claim | residual |
|---|---|---:|
| W1 | cascade output == conv with the composed kernel $H$ | **2.6645e-15** |
| W1 | $\hat H = \prod_k (1 + a_k\hat g_k)$ | **2.2595e-15** |
| W1 | linear cascade is invariant to stage ORDER | **1.7764e-15** |
| W1 | composed support, $B{=}4$, $k{=}7$ | 25 *(measured)* |
| W2 | dimension of the $3{\times}3 * 3{\times}3$ image vs $\dim\mathbb{R}^{5\times5}$ | 17 < 25 |
| W2 | best relative fit of a random $5{\times}5$ as a product | **2.2105e-01** *(measured)* |
| W2 | CONTROL: a genuine product fits to zero | 4.6673e-10 |
| W3 | $\prod_b(1+a_bm_b) = 1 + \sum_b a_bm_b$ (ideal bands) | **0.0000e+00** |
| W3 | order invariance over 20 random permutations | **0.0000e+00** |
| W3 | $g_j * g_k = 0$ for disjoint bands | **0.0000e+00** |
| W4 | mean / max relative cross-term excess | 2.7606e-02 / 8.5224e-02 |
| W4 | **mean / max relative residual of the best one-shot re-fit** | **3.6625e-03 / 1.6165e-02** |
| W4 | cross-term excess at gain scale 0.05 -> 0.40 | 2.2489e-04 -> 1.4224e-02 |
| W5 | product of radial responses is radial | **5.8405e-16** |
| W5 | CONTROL: one oriented stage | 3.8073e-01 |
| W5 | CAVEAT: sampled $k{=}11$ isotropic bank (cascade / one-shot) | 1.4846e-01 / 1.8403e-01 |
| W6 | LINEAR stages commute | **2.3311e-16** |
| W6 | log-log slope of $\|[S_j,S_k]\|$ vs gain scale (predicted 2) | **2.0086** |
| W6 | relative commutator at gain scale 0.02 / 0.32 | 6.2002e-07 / 1.6273e-04 |
| W6 | **ONE-SHOT tied-parameter gradient split, $\alpha$ = 0.05 / 0.20 / 0.50** | **0.0e+00 / 1.07e-09 / 0.0e+00** |
| W6 | **CASCADE tied-parameter gradient split, same $\alpha$** | **1.69e-05 / 2.68e-04 / 1.66e-03** |
| W7 | $|\rho_{\text{GS}} - \rho_{\text{J}}^2|$, consistently ordered tridiagonal | **1.1102e-16** |
| W7 | $\rho_{\text{J}}$ / $\rho_{\text{GS}}$ | 0.7208 / 0.5195 |
| W7 | $\rho_{\text{GS}}$ under order reversal | **0.0000e+00** |
| W7 | $\rho_{\text{GS}}$ spread over 200 random orders (tridiag / dense) | 2.1094e-15 / 1.9358e-08 |
| W8 | mean in-band energy fraction, $k{=}11$ bank | 0.4531 *(measured)* |
| W8 | max leakage asymmetry $L_{jk}/L_{kj}$ | 40.259 *(measured)* |
| W8 | asymmetry needed to flip an order, $\sigma^2 = 10^{-3}$ / 0.05 / 1 | 7.62e+04 / 138.87 / 2.40 |
| W9 | signal-limited: brute-force optimum == dominant-first | 100 % of 100 draws |
| W9 | noise-limited: brute-force optimum == weakest-first | 100 % of 100 draws |
| W9 | $\psi$-sort residual / optimal, $\sigma^2 = 10^{-3}$..1 | 1.0015 / 1.0043 / 1.0064 / 1.0061 / 1.0000 |
| W9 | best sequential / simultaneous, $\sigma^2 = 10^{-3}$ / 0.05 / 1 | **0.4095 / 0.7247 / 0.9902** |
| W9 | worst / best order, same $\sigma^2$ | 1.7405 / 1.1248 / 1.0050 |
| W10 | cascade vs one-shot total error, $B{=}6$, $e = 0.20$ | 1.9860 vs 1.2000 |
| W10 | $\eta^\ast$ at $e = 0.05$ / 0.10 / 0.20 / 0.30 | 0.1061 / 0.1852 / 0.2978 / 0.3760 |
| W10 | excess $= \binom{B}{2}e^2$ at $B{=}2,3,4$ | 2.01e-16 / 3.38e-03 / 1.40e-02 |
| W11 | non-residual disjoint cascade: composed response | **0.0000e+00** |
| W11 | non-residual overlapping cascade: max response | 6.1104e-03 |
| W11 | residual cascade at zero gain is the identity | **0.0000e+00** |
| W11 | $\|\prod(I+J_k)\| \le \prod(1+\|J_k\|)$ | holds (1.1665 <= 1.4224) |
| W12 | MAC anchor: dense $B{=}4$ $k{=}7$ vs measured +5.87 pp | **1.7966e-03** pp |
| W12 | MAC anchor: dense $B{=}4$ $k{=}11$ vs measured +13.15 pp | **2.8697e-03** pp |
| W12 | excess $= (B-1)\cdot\text{OUT}/\text{baseline}$ | **8.8818e-16** |
| W12 | per-stage projection overhead | 0.8094 pp *(measured)* |
| W12 | max stages inside +8.00 % (dense $k{=}7$ / rank-2 sep $k{=}11$) | 3 / 4 |
| W13 | SEQ-T on 5 constructed cascades | 4 FAIL, 1 PASS (steerable 1+2) |
