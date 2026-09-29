# Field + Layer student: theoretical foundation

*Status 2026-09-29.* This is the formal basis for the static-graph student $J_S=a\odot(I-\hat L)+c$ distilled from AdaIR [1]. Tags: **[P]** proven here, **[N]** numerically supported (§8), **[O]** open. Every oracle below fits the clean ground truth in place of $J_T$. The numbers are therefore *representational upper bounds*, not learnability results; for reference, the teacher reaches 30.07 dB on SOTS. All checks ran on CPU over subsets, using the scripts `check_{a..e}.py` in the session scratchpad (they are not in the repo).

## 0 Notation
Everything is per channel. $I,J\in[0,1]^n$ live on an $H\times W$ grid with $16\mid H,W$. The coarse grid has $m=n/256$ nodes at spacing $h=16$.

- $U\in\mathbb R^{n\times m}$ is bilinear ×16 upsampling (PyTorch `align_corners=False`, clamped; it matches `F.interpolate` to $4\cdot10^{-16}$).
- $D=\frac1{256}N^\top$ is 16×16 average pooling, where $N$ is nearest upsampling.
- $S:=DU$, $V_{lo}=\operatorname{ran}U$, and $V_{hi}=\ker D$ (zero block mean).
- The student emits $a=UA$, $c=UC$ and $\hat L=P_{hi}\tilde L$.
- Recommended parameterisation (§4): log-gain $A=E(Z)$, and offset through the **mean-pivot tie** $c=(1-a)\odot\mu+d$, with the fixed pivot $\mu=UDI$ and $d=UD_c$.

## 1 Formation models: what the family represents
**Lemma 1 [P] (the family is universal).** For any $J$, the triple $(a,c,\hat L)=(1,\,P_{lo}(J-I),\,P_{hi}(I-J))$ reproduces $J$ exactly. So "can the family represent $J$" has a trivial answer. The two meaningful quantities are:
- the **field-only error** $\min_{a,c}\|J-aI-c\|$;
- the **layer burden** $\|a^*L^*\|$ of the canonical decomposition (§6), which is what the full-res CNN must learn.

| degradation | forward model | field $(a,c)$ | layer $L$ | status |
|---|---|---|---|---|
| noise | $I=J+n$ | $(1,-P_{lo}n)$ | $P_{hi}n$ | exact; the layer denoises |
| rain | $I=J+R$ | $(1,-P_{lo}R)$ | $P_{hi}R$ | exact; sparse layer |
| haze | $I=tJ+A(1-t)$ | $(t^{-1},A(1-t^{-1}))$ | 0 | approximate (P1a); halos in §7 |
| low light, Retinex | $I=\ell J+n$ | $(\ell^{-1},0)$ | $n$ | approximate (P1a); operator order (denoise, then gain) is correct |
| low light, tone/gamma | $J=f(I)$ | local tangent | 0 | approximate (P1b); use the bank with $g=I$ |
| snow (alpha matte) | $I=(1-\alpha)J+\alpha S$, $\alpha=\alpha_{lo}+\alpha_{hi}$ | $(\frac1{1-\alpha_{lo}},\frac{-\alpha_{lo}S}{1-\alpha_{lo}})$ | $\alpha_{hi}(S-J)$ | exact; opaque or large flakes require inpainting |
| raindrop | $I=(1-M)J+M\,\mathcal W(J)$ (refraction) | $\approx(1,0)$ | $M(J-\mathcal WJ)$ | non-local: the layer must unwarp or inpaint |
| motion blur | $I=k*J+n$ | $\approx(1,0)$ | deconvolution residual | not covered by the affine field (§2) |
| composite | e.g. $I=g(tJ+A(1-t))+R$ | $(\frac1{gt},A(1-\frac1t))$ | $R$ ($tR$ if the rain sits behind the haze) | exact for any smooth gain/veil composed with an additive layer |

The snow row follows from $I=(1-\alpha_{lo})J+\alpha_{lo}S-\alpha_{hi}(J-S)$. In the composite, $c-A_{obs}(1-a)=A(1-g)=A_{obs}(1/g-1)$ with $A_{obs}=gA$. The airlight tie is therefore off by a **per-image constant**, which the mean pivot absorbs (§4).

**Proposition 1 [P] (field-only error).**

(a) *Haze and Retinex.* Suppose $t^{-1}\in C^2$ on a cell, $a$ interpolates $t^{-1}$ at the nodes, and the tie $c=A(1-a)$ holds. Then
$$|J_S-J|=|a-t^{-1}|\,t\,|J-A|\le\tfrac{h^2}{8}\big(\|\partial_{xx}t^{-1}\|_\infty+\|\partial_{yy}t^{-1}\|_\infty\big)\,t\,|J-A|.$$
For $t=e^{-\beta d}$ one has $t\,\partial_{xx}t^{-1}=\beta^2(\partial_x d)^2+\beta\partial_{xx}d$. The least-squares field is no worse in $\ell_2$. Low light is identical with $\ell$ in place of $t$ and tie $c=0$.
*Proof.* The tie gives $aA+c=A$, so $J_S-J=(a-t^{-1})(I-A)$. Substitute $I-A=t(J-A)$ and apply the bilinear interpolation bound. ∎
Where $J\approx A$ (sky), the error vanishes for *any* $a$. Sky boundaries are therefore harmless; only depth edges between textured regions create halos.

(b) *Tone curves.* On a node support whose input range has width $\ell_x$, the minimax affine error is at most $\ell_x^2\max|f''|/16$. The tent bank with $g=I$ (§7) contains the piecewise-linear interpolant, so its error is at most $\max|f''|/(8(K-1)^2)$.

(c) *Blur.* For $k\neq\delta$, no pointwise map inverts $k*$. Measured gain of the affine field: +0.25 dB (§8c).

## 2 Field of operators
The model is $J_S=\sum_{j=0}^{M}A_j\odot\big(h_j*(I-\hat L)\big)+c$. The $h_j$ are fixed small filters with $h_0=\delta$, and the $A_j$ are bilinear coefficient fields. Setting $A_{j\ge1}=0$ recovers the affine field.

**Proposition 2 [P] (what it represents).** Let $(Kf)(x)=\sum_uk(x,u)f(x-u)$ with $k(x,\cdot)=\sum_j\alpha_j(x)h_j+e(x,\cdot)$ and $\alpha_j\in C^2$. Take $A_j$ to be the bilinear interpolant of $\alpha_j$. Then
$$\Big\|Kf-\sum_jA_j\odot(h_j*f)\Big\|_\infty\le\Big[\sup_x\|e(x,\cdot)\|_1+\tfrac{h^2}{8}\sum_j\|\nabla^2\alpha_j\|_\infty\|h_j\|_1\Big]\|f\|_\infty .$$
The family is thus exactly the **slowly varying linear operators whose kernels have a low-rank expansion** in a fixed basis. This is the output-weighted form of space-variant PSF interpolation/PCA [6–9], a smooth low-rank case of filter flow [10], and a 1/16-resolution kernel-prediction net [14]. For deblurring, $K$ is a regularised inverse whose support far exceeds the blur length, so the truncation term $e$ dominates. *Proof.* Triangle inequality plus the interpolation bound. ∎

**Proposition 3 [P] (routing-safe banks).** Assume every $h_j$ with $j\ge1$ has a nonnegative real frequency response, and $A_j\ge0$ (a Relu on the coarse output). Examples of such filters are negative second differences $2\delta-\delta_{+de}-\delta_{-de}$ and directional DoGs $G_{\sigma_1}-G_{\sigma_2}$ with $\sigma_1<\sigma_2$. Then the frozen local response satisfies $H(\omega)=A_0+\sum_jA_j\hat h_j(\omega)\ge A_0=H(0)$. No frequency is attenuated below the DC gain, so the bank cannot become a low-pass smoother.

[N, σ25 noise]
- Sign-constrained banks gain only +0.05 dB (d2) and +0.5 dB (DoG, through mid-band emphasis) over the affine field. Free banks gain +5.9 dB and +6.2 dB.
- The price on blur: +0.3 dB over affine with the full sign constraint, against +1.7 dB with a free bank.
- Constraining only the fine scales ($d\le2$) keeps 81 % of the blur gain and halves the noise take-over.

*NPU cost.* $M$ depthwise convs (3-tap dilated, $k\le7$) on 3 channels, $M{+}2$ bilinear upsamples, and $2(M{+}1)$ Mul/Add. With $M=16$ and RGB-shared fields this is about $3\cdot16\cdot3+18\cdot4+3\cdot34\approx320$ MAC/px, roughly 14 % of one 16→16 3×3 conv. Fuse upsample and combine so that 18 full-res planes are never materialised.

## 3 Identifiability
**Lemma 2 [P] (projectors).**
- $S=s\otimes s$, where $s=\mathrm{tridiag}(\frac18,\frac34,\frac18)$ with end diagonals $\frac78$ (half-sample-symmetric extension).
- Hence $\sigma(S)\subset[\frac14,1]$ (measured $[0.269,1]$) and $\mathbb R^n=V_{lo}\oplus V_{hi}$.
- $P_{lo}=US^{-1}D$ is the *oblique* projector onto $V_{lo}$ along $V_{hi}$, with $DP_{hi}=0$ and $P_{hi}U=0$.
- The FL-V0 operator $I-UD$ is **not** a projector. $D(I-UD)=(I-S)D$ with $\|I-S\|_2=0.73$, and it leaves 34–36 % of the block-mean norm inside $\hat L$.
- Static implementation: $s^{-1}[k]=\sqrt2\rho^{|k|}$ with $\rho=2\sqrt2-3$. So $US^{-1}D$ = AvgPool16, then a separable 7-tap filter $[-.0071,.0416,-.2426,1.4142,\dots]$ at 1/16, then Resize. Error 0.19 % (5 taps: 1.1 %).

*Proof.* The 16-pixel block averages of the bilinear weights are $(\frac18,\frac34,\frac18)$. Gershgorin bounds the spectrum, and the inverse of a symmetric tridiagonal Toeplitz matrix gives the taps. ∎

**Theorem 1 [P] (the decomposition fibre).** Fix $I$ and $J$, and let $M(A)=D\,\mathrm{diag}(1/UA)\,U$.

(i) *Offset vs low-frequency layer.* Fix an admissible $A$ with $M(A)$ invertible. Then $J=a(I-L)+c$ with $L\in V_{hi}$ and $c\in V_{lo}$ has exactly one solution: $C=M^{-1}[D(J/a)-DI]$ and $L=I-(J-c)/a$. Without the projection the solution set is $\{(C+\delta,\,L+U\delta/a)\}$, which is $m$-dimensional. $M(A)$ is strictly diagonally dominant whenever $\max_Ba/\min_Ba<9/7$ on every block $B$.

(ii) *Gain vs layer.* Every admissible $A$ has such a completion. The solution set is therefore an **$m$-dimensional manifold per channel, parameterised by the gain**. Two members differ by
$$L'-L=(1-a/a')\odot(I-L)+(c'-c)/a',$$
a smoothly modulated copy of the scene (image tracking). No static constraint on $(a,c,\hat L)$ alone removes this ambiguity.

(iii) *Identification by exclusion.* Define $E(T,B)=\|W(I-(UT)\odot J-UB)\|^2+\lambda\|T-1\|^2$ with $W=G_\sigma$.
- $E$ is strictly convex for $\lambda>0$.
- For $\lambda=0$, $E$ is strictly convex iff every node is a corner of some cell on which $\{WJ\cdot p,\,p\}$ ($p$ bilinear) are linearly independent. In words: $WJ$ must not be locally a ratio of bilinear functions. Flat regions fail this test, and there the ridge decides.
- The normal equations are the **exclusion conditions** $U^\top(WJ\odot WL)=0$ and $U^\top(WL)=0$. The layer is locally uncorrelated with the scene and locally zero-mean.

*Proof.*
- (i) Subtracting two solutions gives $a(L'-L)=U(C'-C)$; applying $D$ gives $M\delta=0$. For diagonal dominance, $M_{kk}\ge\frac9{16}\min_Ba^{-1}$ and $\sum_{j\ne k}|M_{kj}|\le\frac7{16}\max_Ba^{-1}$ (the rows of $S$).
- (ii) Direct substitution.
- (iii) The matrix $[\mathrm{diag}(WJ)U,\,WU]$ loses rank iff $p\,WJ+q\equiv0$ on the cells for some bilinear $p,q$ that are not both zero. ∎

**Lemma 3 [P] (errors-in-variables bracket, Frisch [11]).** On a node support let $I=tJ^\circ+b+L$ and $J_T=J^\circ+E$, with $J^\circ,L,E$ mutually uncorrelated and $t,b$ constant. Then
$$a_r:=\frac{\mathrm{cov}(J_T,I)}{\mathrm{var}\,I}\le t^{-1}\le a_f:=\frac{\mathrm{var}\,J_T}{\mathrm{cov}(I,J_T)},\qquad \frac{a_r}{a_f}=\rho^2(I,J_T).$$
The restoration-direction fit (the oracle) is biased toward shrinkage. The forward fit is unbiased but blows up as $\rho\to0$. [N: a forward-only fit put $a^*=16$ on 1–5 % of Rain100L nodes, with $|a^*L^*|$ up to 9.6.]

The ambiguity is removed by two kinds of constraint.
- *Static (graph)*: the exact $P_{hi}$, a bounded log-gain, and the tie.
- *Training*: per-path targets (§6), plus an optional exclusion loss $\ell_{ex}=\sum_n\frac{(U^\top(\hat J_c\odot\hat L))_n^2}{(U^\top\hat J_c^2)_n(U^\top\hat L^2)_n}$ with $\hat J_c=P_{hi}J_T$. Losses need not be NPU-legal.

## 4 Stability, conditioning, quantisation
**Proposition 4 [P] (sensitivities).** Write the pivot form as $J=\mu+d+a\odot(I-\hat L-\mu)$ with $a=E(z)$. Then $\partial J/\partial\hat L=-a$, $\partial J/\partial d=1$, $\partial J/\partial\mu=1-a$ and $\partial J/\partial z=\frac{E'}{E}(J-\mu-d)$. Hence
$$|\delta J|\le a_{\max}|\delta\hat L|+(a_{\max}-1)|\delta\mu|+|\delta d|+\kappa_E|J-\mu-d|\,|\delta z|+O(\delta^2),\qquad\kappa_E=\sup E'/E.$$
In the plain form, $|\delta J|\le a_{\max}|\delta\hat L|+|I-\hat L|\,|\delta a|+|\delta c|$, and the range of $c$ grows like $a_{\max}$. The pivot offset satisfies $d\approx\bar J_B-\bar I_B\in[-1,1]$ for every degradation, composites included. [N: on SOTS, $c\in[-2.21,0.22]$ but $d\in[-0.55,0.10]$; FL-V0's hard bound $c\in[-1,1]$ clips.]

*Choice of gain map.*
- The sigmoid map $a=a_{\min}+(a_{\max}-a_{\min})\sigma(z)$ has $\partial\log a/\partial z=\frac{(a-a_{\min})(a_{\max}-a)}{a(a_{\max}-a_{\min})}$. This goes to 0 at both ends, so the gradient dies in dense haze.
- $E_4(z)=(1+z/16)^{16}$ on $\mathrm{Clip}(z)$ costs 4 Muls at 1/16 and gives $E_4(0)=1$ exactly. Its sensitivity is $\partial\log a/\partial z=(1+z/16)^{-1}\in[0.84,1.09]$ over $[\frac14,16]$.
- Train with the same $E_4$ plus a soft range penalty.

*INT8.* Rounding to a grid of step $\Delta$ gives $|\delta|\le\Delta/2$. Uniform INT8 on $a$ has $\Delta_a=(a_{\max}-a_{\min})/255$: 0.035 on $[1,10]$, 0.11 on $[1,30]$, 0.062 on $[\frac14,16]$. This causes two failure modes.
1. *Inexact identity.* If 1 is not on the grid, clean and pure-rain inputs suffer an error up to $\frac{\Delta_a}2 I$. [N: clean BSD68 then reaches only 43.4 dB, 3 grey levels.]
2. *Banding.* Requantised bilinear ramps make a staircase of height $\frac{\Delta_a}2I$ in smooth skies (plain form). In the pivot form the same $\delta a$ multiplies $I-\hat L-\mu\approx0$ in those regions.

Static remedies:
- Log-$a$ with $z$ quantised symmetrically at zero-point 0, so that $a=1$ is exact. Alternatively, an anchored grid $a_{\min}=1-k\Delta_a$; FL-V0's $[0.5,8]$ happens to be anchored, since $0.5/\Delta_a=17$.
- $c$, $d$ and $\hat L$ symmetric with zero-point 0.
- Field path and final combine in A16W8 or FP16. This is the only place where large terms cancel.
- The remaining $a_{\max}|\delta\hat L|$ is intrinsic: the teacher also amplifies input error by $t^{-1}$. Keep $\hat L$ in A16 if $a_{\max}>8$.

**Proposition 5 [P] (static execution and tiling).**
(i) Suppose the layer path has receptive-field radius $\rho$. Tiling with overlap $\ge\rho$ and cropping each tile to its core then equals full-frame evaluation.
(ii) The field depends on whole-frame statistics (airlight, illumination). If the field is estimated per tile as $(a_i,d_i)$, the output jumps across each seam by $|\Delta a\,(I-\hat L-\mu)+\Delta d|$. This is generically nonzero at a fixed location, and no smoothness of either field removes it.

**Rule:** predict the coarse field once per frame on a fixed-size thumbnail. Each tile takes a fixed window of the coarse grid, plus a 1-node apron for the bilinear support. Tile only the layer.

## 5 Gradient routing
For any consistent target (§6), the residual splits exactly **[P]**:
$$r:=J_S-J_T=r_F-a\odot\Delta_L,\qquad r_F=\Delta_a\odot(I-L^*)+\Delta_c,$$
where $\Delta$ denotes student minus target. For $\ell_R=\frac12\|r\|^2$ the gradients are $\nabla_{\tilde L}=-P_{hi}^\top(a\odot r)$, $\nabla_C=U^\top r$ and $\nabla_Z=\mathrm{diag}(E'(Z))\,U^\top((I-\hat L)\odot r)$.

**Proposition 6 [P].**
(a) *Teacher forcing.* Define $\ell_F=\frac12\|a(I-L^*)+c-J_T\|^2=\frac12\|r_F\|^2$ and $\ell_L=\frac12\|a^*(I-\hat L)+c^*-J_T\|^2=\frac12\|a^*\Delta_L\|^2$. These have identically zero cross-path gradients, and
$$\ell_R=\ell_F+\ell_L-\langle r_F,a\Delta_L\rangle+\langle a^*\Delta_L,\Delta_a\Delta_L\rangle+\tfrac12\|\Delta_a\Delta_L\|^2 .$$
(b) *Where the coupling lives.*
- Offset term: because $\Delta_L\in\ker D$, $\langle a\Delta_c,\Delta_L\rangle=\langle(I-ND)(a\Delta_c),\Delta_L\rangle$. This sees only the within-block oscillation of a smooth field.
- Gain term: $\langle a\Delta_a(I-L^*),\Delta_L\rangle$ is the local correlation of the layer error with the scene. It is the Theorem 1(ii) direction and vanishes only under exclusion.
- In Gauss–Newton terms, the normalised field–layer coupling is at most $\cos\theta(V_{lo},V_{hi})$ for offsets: 0.66 for the worst mode, 0.16 for the smoothest non-constant mode, 0 for constants. For gains it reaches 1.

(c) *Frequency routing.* The field sees only tent-weighted local means of $r$. For white noise, $\mathbb E\|NDn\|^2/\mathbb E\|n\|^2=1/256$, while haze residuals are spatially coherent. The same mechanism explains the monolithic imbalance: a coarse encoder mainly receives the block-mean part of the output gradient.

*Assumptions.*
- The two paths have disjoint parameters. A shared stem receives the sum of both paths' gradients.
- The statements hold at the output tensors; network Jacobians can re-mix them.
- Losses are L2. Under L1 the gradient $\mathrm{sign}\,r$ carries no magnitude, so per-path losses should be L2 or Charbonnier.

[N, Table E] At identity initialisation with teacher forcing, the layer receives 1.4 % of its gradient from haze and 98.6 % from rain and noise. The field receives 96.2 % from haze.

## 6 Consistent per-path targets
**Algorithm 1** (per channel; $\sigma=2$; $\lambda=0.0256$ per node; design range $[a_{\min},a_{\max}]$):
1. Smooth: $\tilde I=G_\sigma*I$ and $\tilde J=G_\sigma*J_T$.
2. Forward fit: $T=\arg\min_{T\in[a_{\max}^{-1},a_{\min}^{-1}]}\|\tilde I-(UT)\tilde J-UB\|^2+\lambda\|T-1\|^2$, then $a_f=1/T$. This is a box QP, solved by a primal-dual active set [12].
3. Reverse fit: $a_r=\arg\min_{A\in[a_{\min},a_{\max}]}\|\tilde J-(UA)\tilde I-UC\|^2+\lambda\|A-1\|^2$.
4. Gain, nodewise: $A^*=\Pi_{[a_{\min},a_{\max}]}\Pi_{[a_r\wedge a_f,\,a_r\vee a_f]}(1)$. This is the least-amplifying gain inside the Frisch bracket.
5. Completion: $C^*=M(A^*)^{-1}[D(J_T/a^*)-DI]$ and $L^*=I-(J_T-c^*)/a^*$. For the pivot family, use $(I-\mu,\,J_T-\mu)$ in place of $(I,J_T)$ and read $d^*=c^*$.

**Theorem 2 [P] (consistency).** The output satisfies $a^*\odot(I-L^*)+c^*=J_T$ exactly, with $A^*$ in range, $c^*\in V_{lo}$ and $L^*\in V_{hi}$. It is the unique member of the fibre (Theorem 1) with gain $A^*$. $A^*$ is Lipschitz in $(I,J_T)$, because steps 2–3 are strictly convex and the projections are 1-Lipschitz. $C^*$ and $L^*$ are Lipschitz as long as $M(A^*)$ stays invertible. Consequently, the response loss and both per-path losses share an exact common minimiser: they never conflict at the optimum.
*Proof.* Exactness holds by construction. $DL^*=DI-D(J_T/a^*)+MC^*=0$. Uniqueness is Theorem 1(i). ∎

In pure haze, Lemma 3 gives $a^*=t^{-1}$. For additive layers the bracket contains 1, so $a^*=1$.
[N] Reconstruction error $\le6.7\cdot10^{-16}$. $\max|DL^*|\le9\cdot10^{-15}$. $M(A^*)$ is diagonally dominant in 100 % of rows across 120 images. By contrast, naive targets (reverse field plus $P_{hi}(I-J_T)$) recompose to only 28.7 / 35.2 / 29.3 dB.

## 7 Halos and the guidance-indexed bank
**Proposition 7 [P].**

(a) *Lower bound for any single field.* Let an axis-aligned depth edge bisect a cell, with $t=t_1|t_2$, $|J-A|\ge\kappa$ and $\Delta=|t_1^{-1}-t_2^{-1}|$. Along the edge normal a bilinear $a$ is linear, and the best line through a centred step leaves mean square $\Delta^2/16$. Hence
$$\frac1{|Q|}\int_Q(J_S-J)^2\ge\frac{\kappa^2t_{\min}^2\Delta^2}{16},$$
however the field is fitted. For $t=0.9|0.3$ and $\kappa=0.3$, the cell PSNR is at most 26 dB.

(b) *The bank.* Define
$$J_S=\sum_{k=0}^{K-1}w_k(g)\odot\big(a_k\odot(I-\hat L)+c_k\big),\quad w_k=r_{k-1}-2r_k+r_{k+1},\quad r_j=\mathrm{Relu}(u-j),\quad u=(K-1)\,\mathrm{Clip}(g,0,1).$$
- The $w_k$ are linear B-splines: nonnegative, summing to 1 by telescoping, with at most two nonzero at any pixel.
- This is exactly bilateral-grid trilinear slicing [4,5], implemented without Gather, Div or Abs.
- If the ideal gain is $a=F(x,g(x))$ with $F\in C^2$, the error is at most $[\frac{h^2}8\|\partial_x^2F\|+\frac{\delta^2}8\|\partial_g^2F\|]\,t|J-A|$ with $\delta=\frac1{K-1}$. That is $O(K^{-2})$ in $g$.
- At a depth edge whose two sides occupy disjoint tent supports, each side uses its own smooth coefficients, and the edge costs nothing beyond the smooth case.
- If $g$ does not separate the sides, the bank reduces to the single field, which it contains ($a_k\equiv a$).
- $K$ is fixed. All $K$ fields are computed for every image and combined with soft weights: no grid_sample, argmax or top-k.

*Cost* per pixel and channel:
- Affine combine: about 11 ops (two bilinear upsamples ≈ 8 MAC, plus Sub, Mul, Add).
- Bank: about $11K+4(K+2)/C$ ops, i.e. roughly $K\times$. The coarse head adds $2KC$ channels at 1/16, which is negligible.
- Memory: $2KC$ full-res planes unless upsampling and combining are fused per tile.

## 8 Numerical checks
**(a) Constrained oracle.** Mean PSNR (dB) on 60 SOTS-outdoor / 30 Rain100L / 30 BSD68 σ25. The field is fitted to ground truth by exact bilinear least squares (box QP, per channel).

| field | SOTS | Rain100L | BSD68 σ25 |
|---|---|---|---|
| input | 15.86 | 25.02 | 20.50 |
| guided filter r16@1/16 (`affine_oracle.py`) | 40.95 | 28.26 | 23.92 |
| exact bilinear LS, $a$ free | 44.32 | 30.26 | 25.32 |
| $a\in[1,8]$ (old rule $a\ge1$) | 44.30 | 26.57 | 20.58 |
| $a\in[\frac14,4]$, $[\frac14,8]$, $[\frac14,16]$ (identical) | 44.32 | 29.98 | 24.99 |
| Alg. 1 field part $a^*I+c^*$ | 42.87 | 27.23 | 20.79 |
| layer burden $\lVert a^*L^*\rVert^2/\lVert I-J\rVert^2$ | 0.24 % | 60.8 % | 94.8 % |
| LS gain, 0.5/50/99.5 % quantiles | .88 / 1.30 / 2.54 | −.44 / .81 / 1.41 | −.33 / .32 / 1.06 |
| target gain $a^*$, 0.5/50/99.5 % | .97 / 1.24 / 2.39 | .42 / 1.00 / 1.37 | .69 / 1.00 / 1.26 |

**(b) Halo band.** 40 SOTS images. $E_t$ is the sharpest 5 % of transmission change (estimated from the pair, with $A$ read from the filename), dilated ±4 px; it covers 3.6 % of pixels. $E_J$ is the top-10 % clean-image gradient, dilated ±2 px.

| field | all | $E_t$ | $E_J$ | rest |
|---|---|---|---|---|
| K=1 | 44.11 | 39.68 | 41.09 | 46.09 |
| K=2 / 4 / 8, dark-channel $g$ | 44.54 / 44.66 / 44.78 | 40.18 / 40.39 / 40.60 | 41.54 / 41.69 / 41.84 | 46.47 / 46.56 / 46.64 |
| K=4, luminance $g$ | 44.94 | 40.91 | 42.03 | 46.75 |
| K=2 / 4, oracle $g=\hat t$ | 45.00 / 45.37 | 41.43 / 41.81 | 42.16 / 42.56 | 46.73 / 47.07 |

- The single field is 6.4 dB worse in $E_t$ than in the rest of the image.
- K=4 removes 15 % (dark-channel), 25 % (luminance) and 39 % (oracle $t$) of the band MSE. Returns diminish with K.
- Most of the remaining gap persists even with oracle guidance, so it is not a halo effect (JPEG artefacts, texture edges).

**(c) Field of operators.** BSD68. 16 uniform linear-motion blurs with $L\in\{9,13,17,21\}$ and random angles, plus 8 space-variant blurs (two orthogonal $L=15$ kernels blended by a horizontal ramp). Noise σ=1/255 and 8-bit rounding; a 24-px border is excluded. Banks: **d2** = identity + 16 negative second differences (4 orientations × dilations 1, 2, 4, 8); **DoG** = identity + 16 directional DoGs.

| method | uniform blur | space-variant blur | σ25 noise (no blur) |
|---|---|---|---|
| input / affine field | 23.83 / 24.08 | 22.13 / 22.67 | 20.58 / 23.06 |
| global 17-filter operator | 24.59 | 23.15 | 27.04 |
| operator field d2: free / sign / fine-sign | 25.77 / 24.39 / 25.41 | 24.87 / 23.66 / 24.48 | 28.94 / 23.11 / 25.94 |
| operator field DoG: free / sign | 24.94 / 24.39 | 23.95 / 23.55 | 29.23 / 23.55 |
| Wiener with true kernel, oracle NSR | 27.69 | — | — |

- The operator field recovers about half of the known-kernel Wiener gain without knowing the kernel.
- Its lead over a global operator grows when the blur varies in space (+1.7 dB vs +1.2 dB).
- The same free bank is also an oracle denoiser, which is why the sign constraint of Prop. 3 matters.

**(d) Identifiability** (3 SOTS + 3 Rain100L, green channel).
- Gain-perturbed members ($1.25A^*$ and $A^*e^{0.3\xi}$) reconstruct $J$ exactly with $\max|DL|<10^{-14}$. The projection therefore cannot tell them apart.
- They differ from the target by $\|\Delta L\|/\|L^*\|=1.7$–4.7 (haze) and 0.28–0.70 (rain). For $1.25A^*$, $\mathrm{corr}(\Delta L,P_{hi}J)=0.99$: pure image tracking.
- The exclusion statistic (mean local corr² between $L$ and the scene) separates target from perturbed members: 0.31–0.38 vs 0.42–0.62 (haze), 0.04–0.06 vs 0.19–0.35 (rain). Haze $L^*$ is tiny but aligned with edges, so its normalised value is not near 0.
- Offset perturbations without the projection leave $\max|DL|=0.08$–0.13. Re-completion returns $L^*$ exactly.
- $I-UD$ leaves 34–36 % of the block-mean norm; the exact projector leaves $5\cdot10^{-16}$.
- Weakly excited nodes (local variance $<10^{-4}$, where the ridge decides): 7–27 % in haze, 0.5–5.5 % in rain.

**(e) Gradient routing.** Share of per-image gradient energy by task. L2 loss, identity initialisation $J_S=I$, same 120 images as (a).

| tensor receiving the gradient | haze | rain | noise |
|---|---|---|---|
| monolithic, full-res output | 70.9 | 9.4 | 19.6 |
| monolithic, 1/16 block-mean part (L2 / L1) | 95.9 / 84.2 | 3.8 / 15.2 | 0.3 / 0.6 |
| design, response loss → field / → layer | 95.8 / 9.5 | 3.8 / 23.7 | 0.4 / 66.8 |
| design, teacher-forced → field / → layer | 96.2 / 1.4 | 3.5 / 21.1 | 0.3 / 77.5 |

The coarse monolithic proxy (84–96 % haze, 4–15 % rain) brackets the measured encoder split of the current student (85–92 % dehaze, 2.5–9 % derain).

**(e2) Quantisation.** Recomposition PSNR of the exact targets against the float result, on 10 SOTS / 5 Rain100L / 5 clean BSD68 (identity case).

| scheme | SOTS | Rain | clean |
|---|---|---|---|
| S1: W8A8 plain; uniform $a\in[\frac14,16]$; asymmetric $c$ | 38.93 | 40.65 | 43.39 |
| S2: S1 with anchored grid ($a=1$ exact) and symmetric $c$ | 38.81 | 40.04 | exact |
| S3: W8A8 log-$a$ + mean pivot (8-bit $\mu$) | 50.79 | 53.27 | exact |
| S4: A16 field + combine, INT8 $\hat L$ | 52.39 | 55.83 | 93.9 |
| S5: A16 everywhere | 85.6 | 88.3 | 93.9 |

- On flat SOTS regions, going from S1 to S3 raises PSNR from 38.4 to 54.1 dB.
- The worst errors of S1, S2, S4 and S5 (17–20 grey levels) come from $c^*$ leaving its calibrated range. $d$ never clips (S3 worst case: 4.8 grey levels).

## 9 Summary
| # | statement | status |
|---|---|---|
| L1 | the family is universal; the layer burden is what matters | P |
| P1 | field error $O(h^2\nabla^2t^{-1})\,t\,\lvert J-A\rvert$; tone $\ell_x^2f''/16$, improved by the bank to $f''/8(K-1)^2$ | P; N (44.3 dB on SOTS) |
| P2 | operator field = smooth low-rank filter flow, with error bound | P; N (+1.9 / +2.7 dB on blur) |
| P3 | nonnegative bank ⇒ $H(\omega)\ge H(0)$, so no smoothing | P; N |
| L2 | $\sigma(S)\subset[\frac14,1]$; exact oblique projector; the naive version leaks | P; N |
| T1 | offset–layer unique after projection; gain–layer $m$-dimensional; exclusion identifies | P; N (d) |
| L3 | Frisch bracket $a_r\le t^{-1}\le a_f$ | P (population); nodewise transfer is heuristic |
| P4 | sensitivities; log-$a$ + pivot + A16 | P; N (e2, +12 dB) |
| P5 | field once per frame; tile only the layer | P |
| P6 | residual split; teacher forcing gives zero cross-gradients; coupling bounds | P (output level); N (e) |
| T2 | targets are consistent, unique and Lipschitz | P; N ($10^{-15}$) |
| P7 | single-field halo lower bound; bank error $O(h^2+K^{-2})$ | P; N (b) |
| — | learnability, decoupling through a shared stem, gain ranges for LOL / GoPro / snow / CDD-11 | O |

**Design rules.**
1. **Gain.** Use $a=E_4(\mathrm{Clip}\,z)$. Drop the rule $a\ge1$: it costs 3.4 dB on rain and 4.4 dB on noise in the oracle. $a_{\min}=\frac14$ costs at most 0.33 dB. $a_{\max}=4$ suffices for SOTS (99.5 % of gains are below 2.54). Set $a_{\max}$ for LOL from the 99.5 % Algorithm-1 gain on LOL-train (not measured here).
2. **Offset.** Parameterise it through the mean-pivot tie $c=(1-a)\mu+d$ with $d\in[-1,1]$, and keep the tie always on. Never bound $c$ directly.
3. **Layer.** Use the exact projector $US^{-1}D$ (7-tap filter at 1/16), not Up∘Pool.
4. **Quantisation.** Quantise $z$, $d$ and $\hat L$ symmetrically with zero-point 0. Run the field path and the final combine in A16W8 or FP16. Keep $\hat L$ in A16 if $a_{\max}>8$.
5. **Targets.** Use Algorithm 1 only; never the pure forward or the pure reverse fit. Per-path losses should be L2 or Charbonnier, teacher-forced first and then annealed toward the response KD. $\ell_{ex}$ is optional.
6. **Bank.** Fixed $K=4$, all fields always computed, Relu-hinge tents. Use a learned guidance $g=\mathrm{Clip}(1{\times}1(I))$ initialised to luminance.
7. **Operator field.** Only for blur-type tasks, with fine-scale sign constraints (81 % of the blur gain, half the noise take-over). Otherwise leave blur, raindrop and large snow to the layer.
8. **Execution.** Compute the field once per frame on a fixed thumbnail. Tile only the layer, with overlap ≥ its receptive field.

**Risks.**
- The oracles fit ground truth, not $J_T$; teacher artefacts may track the image.
- The halo band keeps a gap of about 5 dB even with oracle guidance.
- Decoupling is proven at the output tensors, not through a shared stem.
- The Frisch bracket is applied nodewise to coupled fits, which is a heuristic step.
- The exclusion statistic is only moderately small for haze.
- LOL, GoPro, Snow100K/CSD, raindrop and CDD-11 were not measured locally.

**References.** [1] Cui et al., AdaIR, ICLR 2025, arXiv:2403.14614. [2] He, Sun, Tang, Guided image filtering, TPAMI 2013. [3] He, Sun, Tang, Dark channel prior, CVPR 2009. [4] Gharbi et al., HDRNet, SIGGRAPH 2017, arXiv:1707.02880. [5] Chen, Paris, Durand, Bilateral grid, SIGGRAPH 2007. [6] Nagy, O'Leary, Restoring images degraded by spatially variant blur, SIAM J. Sci. Comput. 1998. [7] Flicker, Rigaut, Anisoplanatic deconvolution of AO images, JOSA A 2005. [8] Hirsch et al., Efficient filter flow, CVPR 2010. [9] Denis et al., Fast approximations of shift-variant blur, IJCV 2015. [10] Seitz, Baker, Filter flow, ICCV 2009. [11] Frisch 1934; Fuller, *Measurement Error Models*, 1987. [12] Hintermüller, Ito, Kunisch, SIAM J. Optim. 2003. [13] Jacob et al., Integer-arithmetic-only inference, CVPR 2018. [14] Mildenhall et al., Kernel prediction networks, CVPR 2018. Datasets: SOTS/RESIDE, Rain100L, BSD68, LOL, GoPro, Snow100K, CSD, Raindrop, CDD-11.
