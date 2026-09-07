# Should we distil each degradation from its own specialist teacher?

**A derivation, not a literature review.** Written 2026-09-07.

We currently distil from one all-in-one AdaIR teacher (`adair3d`). We also hold three
single-task specialists (`weights_stable/models/adair-single-{denoise,derain,dehaze}.ckpt`,
all verified to load onto the same `AdaIR(decoder=True)`, 28,784,824 params —
`reports/checkpoint_audit.md`). The intuitive argument for switching is:

> An all-in-one teacher does not know which degradation it is looking at, so it must hedge.
> A specialist does know. We know too, because we synthesise the degradation. So a specialist
> target carries information the all-in-one teacher was forced to throw away.

This document makes that argument precise, finds the exact quantity it names, shows that the
quantity is **almost certainly ~0 in our setting**, and derives what should be measured
instead — with a per-task dB prediction and a power calculation.

The short version is at the end (§10). The honest limitations are in §7 and §11 and are not
optional reading: the headline identity assumes an MSE-optimal teacher, and **AdaIR's teacher
was trained under L1** (`third_party/AdaIR/train.py:21`, `self.loss_fn = nn.L1Loss()`).

---

## 1. Setup and notation

Let

* $d \in \mathcal{D} = \{\mathrm{denoise}, \mathrm{derain}, \mathrm{dehaze}\}$ be the degradation
  type, drawn with prior $\pi_d = P(d)$;
* $y \in [0,1]^{n}$ be the clean image ($n = 3HW$ scalar entries, AdaIR's `[0,1]` float RGB
  convention — `reports/eval_conventions.md`);
* $x = \mathcal{A}_d(y, \xi)$ be the degraded observation, where $\xi$ is the nuisance
  realisation (noise draw at $\sigma \in \{15,25,50\}$, rain layer, haze transmission/airlight).

This induces a joint $p(y, d, x)$. Write the two conditional means

$$
m_d(x) \;:=\; \mathbb{E}[\,y \mid x, d\,],
\qquad
\bar m(x) \;:=\; \mathbb{E}[\,y \mid x\,],
$$

and the **degradation posterior**

$$
p(d \mid x) \;=\; \frac{\pi_d\, p(x \mid d)}{\sum_{d'} \pi_{d'} p(x \mid d')}.
$$

### Assumptions

* **(A1) MSE-optimal teachers, unrestricted class.** The all-in-one teacher $T_{\mathrm{aio}}$
  and each specialist $T_d$ are the population minimisers of squared error over all measurable
  functions of their inputs. Then $T^\star_{\mathrm{aio}} = \bar m$ and $T^\star_d = m_d$.
* **(A2) Common generative law.** All four teachers were trained on the same $p(y)$ and the same
  degradation operators $\mathcal{A}_d$, and these match the ones we synthesise.
* **(A3) Common prior.** The all-in-one teacher's training mixture uses the same $\pi_d$ that
  defines $\bar m$.
* **(A4) Population limit for the student.** Student statements are about population risk over a
  function class $\mathcal{S}$, not about a particular optimisation run.
* **(A5) Labels available to us at training time.** True: we synthesise $d$, so $d$ is a
  training-time observable even though it is not an inference-time input.
* **(A6) No clipping / quantisation.** Ignore the `uint8` cast in `src/data/degradations.py` and
  the `np.clip(·,0,1)` in the metric. Both are mild; see §7.6.

**Every one of A1–A3 is false for our actual checkpoints.** That is the point of §7, and it is
what turns a clean theory into a *measurement design* rather than a conclusion.

---

## 2. The all-in-one teacher is a posterior mixture of the specialists

Under (A1), by the tower property,

$$
\boxed{\;T^\star_{\mathrm{aio}}(x) \;=\; \mathbb{E}[y \mid x] \;=\; \sum_{d \in \mathcal{D}} P(d \mid x)\, \mathbb{E}[y \mid x, d] \;=\; \sum_d p(d\mid x)\, T^\star_d(x)\;}
\tag{2.1}
$$

So the ideal all-in-one teacher is *exactly* the posterior-weighted average of the ideal
specialists. It does not "lose" information in any mysterious sense — it computes the correct
Bayes estimate under uncertainty about $d$. The specialist is better **only where that
uncertainty is real**.

Define the **target discrepancy** for degradation $d$:

$$
\Delta_d(x) \;:=\; T^\star_{\mathrm{aio}}(x) - T^\star_d(x)
\;\overset{(2.1)}{=}\; \sum_{d'} p(d'\mid x)\big(m_{d'}(x) - m_d(x)\big)
\;=\; \bar m(x) - m_d(x).
\tag{2.2}
$$

---

## 3. The exact identity: it is a law-of-total-variance term

Take the expectation of $\|\Delta_d(x)\|^2$ over the **joint** $(x,d) \sim p$ — which is exactly
the distribution our mixed-task sampler draws from (`configs/train/s11_w24_kd.yaml`,
`data.mixed_task: true`):

$$
\mathbb{E}_{(x,d)}\big\|T^\star_{\mathrm{aio}}(x) - T^\star_d(x)\big\|^2
= \mathbb{E}_x\Big[\textstyle\sum_d p(d\mid x)\,\|m_d(x) - \bar m(x)\|^2\Big].
$$

The inner sum is the trace of the covariance of the random vector $m_D(x)$,
$D \sim p(\cdot\mid x)$. Define the **degradation-ambiguity density**

$$
\boxed{\;V(x) \;:=\; \operatorname{tr}\operatorname{Var}_{D \sim p(\cdot \mid x)}\!\big(m_D(x)\big)
\;=\; \sum_d p(d\mid x)\,\big\|m_d(x) - \bar m(x)\big\|^2
\;=\; \tfrac12 \sum_{d,d'} p(d\mid x)\,p(d'\mid x)\,\big\|m_d(x)-m_{d'}(x)\big\|^2 \;}
\tag{3.1}
$$

so that

$$
\boxed{\;\mathbb{E}_{(x,d)}\big\|T^\star_{\mathrm{aio}}(x) - T^\star_d(x)\big\|^2 \;=\; \mathbb{E}_x\big[V(x)\big].\;}
\tag{3.2}
$$

By the law of total variance applied to $y$ given $x$, with $d$ as the auxiliary variable,

$$
\underbrace{\operatorname{tr}\operatorname{Var}(y \mid x)}_{\text{total posterior ambiguity}}
\;=\;
\underbrace{\mathbb{E}_{d\mid x}\big[\operatorname{tr}\operatorname{Var}(y \mid x, d)\big]}_{\text{within-degradation: irreducible even for a specialist}}
\;+\;
\underbrace{V(x)}_{\text{between-degradation: what the specialist recovers}}
\tag{3.3}
$$

hence the interpretation that matters:

$$
\boxed{\;\mathbb{E}[V] \;=\; \mathbb{E}\big[\operatorname{tr}\operatorname{Var}(y\mid x)\big] \;-\; \mathbb{E}\big[\operatorname{tr}\operatorname{Var}(y \mid x, d)\big]\;}
\tag{3.4}
$$

**$\mathbb{E}[V]$ is precisely the portion of the clean image's posterior variance that is
explained by knowing the degradation label.** It is an $L^2$ analogue of the mutual information
between $y$ and $d$ given $x$. This is the entire content of the "the all-in-one teacher had to
marginalise" argument, stated exactly.

**Per-task form** (this is the one we can measure, because we measure per task):

$$
G_d \;:=\; \mathbb{E}_{x \mid d}\big\|T^\star_{\mathrm{aio}}(x) - T^\star_d(x)\big\|^2
= \mathbb{E}_{x\mid d}\big\|\bar m(x) - m_d(x)\big\|^2,
\qquad
\sum_d \pi_d\, G_d = \mathbb{E}[V].
\tag{3.5}
$$

### 3.1 A second, directly testable identity

Fix $d$ and expand the all-in-one teacher's own risk on task $d$:

$$
\mathbb{E}_{x,y \mid d}\big\|\bar m(x) - y\big\|^2
= \mathbb{E}_{x,y\mid d}\big\|m_d(x) - y\big\|^2 + \mathbb{E}_{x\mid d}\big\|\bar m(x) - m_d(x)\big\|^2
+ 2\,\mathbb{E}_{x\mid d}\big\langle \bar m(x)-m_d(x),\; \underbrace{\mathbb{E}[\,m_d(x)-y \mid x,d\,]}_{=\,0}\big\rangle,
$$

so the cross term vanishes and

$$
\boxed{\;\underbrace{R_{\mathrm{aio}}(d)}_{\text{all-in-one MSE on task }d} \;=\; \underbrace{R_{\mathrm{spec}}(d)}_{\text{specialist MSE on task }d} \;+\; \underbrace{G_d}_{\text{ambiguity}}\;}
\tag{3.6}
$$

This is a **falsifiable prediction on our checkpoints**: under the ideal theory, the all-in-one
teacher's *excess* squared error on task $d$ equals, exactly, the mean squared *disagreement*
between the two teachers on task $d$. Nothing else. §8 turns this into the primary measurement.

---

## 4. The collapse limit: identifiable degradation ⇒ the term is zero

Define the **posterior confusion**

$$
\varepsilon(x) \;:=\; 1 - \max_{d} p(d \mid x) \;\in\; [0,\, 1 - 1/|\mathcal{D}|].
$$

$\varepsilon(x)$ is the Bayes error of the degradation-classification problem at $x$.

### 4.1 Exact collapse

If $p(\cdot \mid x) = \delta_{d^\star(x)}$ (i.e. $\varepsilon(x)=0$) then (2.1) gives
$\bar m(x) = m_{d^\star(x)}(x)$, and since the true $d = d^\star(x)$ almost surely,

$$
\Delta_d(x) = 0, \qquad V(x) = 0, \qquad T^\star_{\mathrm{aio}} \equiv T^\star_d \text{ on } \operatorname{supp} p(x\mid d).
$$

**The two targets are the same function.** Multi-teacher KD is then not "a small improvement" —
it is *literally the same training signal*, and any measured difference between a single-teacher
and a multi-teacher run is protocol, teacher error, or noise.

### 4.2 Quantitative collapse rate

From the pairwise form in (3.1), with $\mathrm{diam}(x) := \max_{d,d'}\|m_d(x)-m_{d'}(x)\|$:

$$
V(x) \;\le\; \tfrac12\Big(1 - \textstyle\sum_d p(d\mid x)^2\Big)\,\mathrm{diam}(x)^2 .
$$

With $p_{\max} = 1-\varepsilon$ we have $\sum_d p_d^2 \ge (1-\varepsilon)^2$, so
$1 - \sum_d p_d^2 \le 2\varepsilon - \varepsilon^2 \le 2\varepsilon$, giving

$$
\boxed{\;V(x) \;\le\; \varepsilon(x)\,\mathrm{diam}(x)^2, \qquad \|\Delta_d(x)\| \;\le\; \varepsilon(x)\,\mathrm{diam}(x). \;}
\tag{4.1}
$$

**The ambiguity vanishes linearly in the posterior confusion.** Halving the degradation
classifier's Bayes error halves the maximum possible multi-teacher benefit in MSE.

### 4.3 Why this is the fatal fact for our protocol

Our three degradations are close to perfectly separable from $x$ alone:

* additive white Gaussian noise at $\sigma \in \{15,25,50\}$ on the 0–255 scale
  (`src/data/degradations.py`) — a flat, high-frequency, spatially stationary residual;
* Rain100L streaks — oriented, sparse, high-contrast, strongly anisotropic;
* RESIDE/OTS haze — a low-frequency contrast and airlight shift with a characteristic
  dark-channel signature.

A trivial classifier separates these. Our own student already carries a degradation head
(`src/models/degradation_head.py`, cross-entropy at `src/train/trainer.py:736` under
`distill.aux_weight`), and the DCP prior and oriented-streak gates in
`configs/train/s11_w24_kd.yaml` exist precisely because these cues are *easy*. So the expectation
is $\varepsilon \lesssim 10^{-2}$, and by (4.1)

$$
\mathbb{E}[V] \;\lesssim\; 10^{-2} \cdot \mathbb{E}[\mathrm{diam}^2].
$$

§8.3 says how to measure both factors rather than assume them.

### 4.4 Loss-agnostic version of the collapse (this survives §7.1)

The collapse does **not** depend on MSE. The mixture and the true component satisfy

$$
\mathrm{TV}\big(p(y\mid x),\; p(y \mid x, d)\big)
= \tfrac12\!\int\!\Big|\textstyle\sum_{d'\neq d} p(d'\mid x)\big(p(y\mid x,d')-p(y\mid x,d)\big)\Big|\,dy
\;\le\; 1 - p(d\mid x) = \varepsilon(x).
\tag{4.2}
$$

Therefore **any** statistic that is Lipschitz with respect to total variation moves by
$O(\varepsilon)$:

* **Conditional mean** (MSE-optimal act), on bounded support $[0,1]$ per coordinate:
  $|\bar m_j(x) - m_{d,j}(x)| \le \varepsilon(x)$, so $\|\Delta_d(x)\|^2 \le n\,\varepsilon(x)^2$.
* **Conditional median** (L1-optimal act — the relevant one for AdaIR, §7.1): if the marginal
  density of $y_j \mid x,d$ is at least $f_{\min}$ on a neighbourhood of its median, then
  $|\mathrm{med}_{\mathrm{mix}} - \mathrm{med}_d| \le \varepsilon(x)/f_{\min}$.
* Any $\rho$-quantile, and any M-estimator with bounded influence function — same $O(\varepsilon)$
  rate.

**So the central conclusion — that identifiable degradation kills the conditioning benefit — is
robust to the teacher's training loss, to Charbonnier vs L1 vs MSE, and to the exact form of the
KD term.** That robustness is what makes it worth acting on despite §7.

---

## 5. Consequence for the student

Let the student be $f \in \mathcal{S}$. Deployment is **task-blind**: at inference $f$ sees only
$x$ (no oracle degradation label). Training-time targets, however, may use $d$ (A5) — privileged
information in the *targets* is legitimate.

### 5.1 The population optimum is unchanged by multi-teacher targets (MSE)

Consider pure response-KD with per-sample specialist targets, squared loss:

$$
\mathcal{L}_{\mathrm{multi}}(f) \;=\; \mathbb{E}_{(x,d)}\big\|f(x) - T_{d}(x)\big\|^2 .
$$

Condition on $x$ and use the bias–variance split over $D \sim p(\cdot\mid x)$:

$$
\boxed{\;\mathcal{L}_{\mathrm{multi}}(f)
= \underbrace{\mathbb{E}_x\big\|f(x) - \mathbb{E}_{d\mid x}[T_d(x)]\big\|^2}_{\text{same shape as single-teacher KD}}
\;+\; \underbrace{\mathbb{E}_x\Big[\operatorname{tr}\operatorname{Var}_{d\mid x}\big(T_d(x)\big)\Big]}_{\text{constant in } f}\;}
\tag{5.1}
$$

With **ideal** teachers, $\mathbb{E}_{d\mid x}[T^\star_d(x)] = \bar m(x) = T^\star_{\mathrm{aio}}(x)$
by (2.1), and the constant is $\mathbb{E}[V]$. Hence:

> **Proposition 1 (no free lunch for a task-blind student).** Under (A1)–(A4), with squared KD
> loss and a task-blind student, distilling from per-sample ideal specialists and distilling from
> the ideal all-in-one teacher have **the same population minimiser over $\mathcal{S}$**, for
> *any* $\mathcal{S}$. The two objectives differ by the additive constant $\mathbb{E}[V]$, which
> is an irreducible floor on the multi-teacher KD loss value and contributes nothing to the
> gradient in expectation — only extra gradient variance.

This is the first thing the intuitive argument gets wrong. Feeding a task-blind student a target
conditioned on $d$ does not make the student conditioned on $d$; the student can only fit the
posterior average of the targets, which is the all-in-one teacher again.

### 5.2 Where the benefit actually lives: task conditioning

Now let the student be **task-conditioned**, $f(x, d)$ (an explicit FiLM/routing input, or an
internally inferred $\hat d(x)$). Over unrestricted classes,

$$
\min_{f(\cdot)} \mathbb{E}\|f(x)-y\|^2 = \mathbb{E}\big[\operatorname{tr}\operatorname{Var}(y\mid x)\big],
\qquad
\min_{f(\cdot,\cdot)} \mathbb{E}\|f(x,d)-y\|^2 = \mathbb{E}\big[\operatorname{tr}\operatorname{Var}(y\mid x,d)\big],
$$

so by (3.4):

> **Proposition 2 (exact value of conditioning).** The gap in achievable MSE between the best
> task-blind and the best task-conditioned restorer is exactly
> $$\min_{f(\cdot)} R(f) \;-\; \min_{f(\cdot,\cdot)} R(f) \;=\; \mathbb{E}[V].$$

> **Proposition 3 (the precise upper-bound statement).** Under (A1)–(A4), *every* benefit
> attributable to the specialist-versus-all-in-one distinction — any routing scheme, any gating,
> any per-task teacher assignment, any amount of multi-teacher machinery — is bounded above by
> $\mathbb{E}[V]$ in MSE, hence per task by
> $$\Delta\mathrm{PSNR}_{\max}(d) \;=\; 10\log_{10}\!\frac{R_{\mathrm{aio}}(d)}{R_{\mathrm{aio}}(d)-G_d}\ \text{dB}.$$
> If $\varepsilon \to 0$ then $\mathbb{E}[V] \to 0$ and the bound is $0$ dB: **multi-teacher KD
> buys nothing beyond protocol differences.**

### 5.3 The condition for strict improvement

Combining Propositions 1–3, replacing the all-in-one KD target with specialist targets
**strictly** reduces the student's achievable risk if and only if **both** hold:

$$
\boxed{
\textbf{(C1)}\;\; \mathbb{E}[V] > 0 \;\;\Longleftrightarrow\;\; \varepsilon(x)>0 \text{ and } m_d(x)\neq m_{d'}(x) \text{ on a set of positive measure,}
}
$$

$$
\boxed{
\textbf{(C2)}\;\; \mathcal{S} \text{ can represent the conditioning: } \exists f\in\mathcal{S} \text{ closer to } m_{d(\cdot)} \text{ than the best } f\in\mathcal{S} \text{ is to } \bar m .
}
$$

(C1) is the ambiguity condition; (C2) is a capacity/architecture condition. **Both are required.**
(C1) without (C2) is Proposition 1: same optimum, more gradient noise. (C2) without (C1) is
vacuous: there is nothing to condition on.

And note the trap: (C1) and (C2) are in tension. If $\varepsilon$ is large enough for (C1) to
bite, then $d$ is genuinely hard to read from $x$, so the student cannot infer it either and (C2)
becomes hard. If $\varepsilon \approx 0$ so that (C2) is trivially satisfiable — the student can
infer $d$ for free — then (C1) is empty. **The regime where multi-teacher KD helps is narrow, and
our protocol is not in it.**

### 5.4 What multi-teacher KD really reduces to for us (non-ideal teachers)

Drop (A1). Write the real checkpoints as ideal plus error:

$$
T_{\mathrm{aio}} = \bar m + b_{\mathrm{aio}}, \qquad T_d = m_d + b_d .
$$

Then the measured disagreement is

$$
\big\|T_{\mathrm{aio}}(x)-T_d(x)\big\|^2 = \big\|\underbrace{\Delta_d(x)}_{\text{ambiguity, } O(\varepsilon)} + \underbrace{b_{\mathrm{aio}}(x)-b_d(x)}_{\text{teacher-quality \& protocol difference}}\big\|^2 .
\tag{5.2}
$$

Re-run (5.1) with real teachers: the task-blind student's population optimum becomes

$$
f^\star(x) = \mathbb{E}_{d\mid x}\big[T_d(x)\big] = \bar m(x) + \mathbb{E}_{d\mid x}\big[b_d(x)\big]
\;\xrightarrow[\;\varepsilon\to 0\;]{}\; m_{d(x)}(x) + b_{d(x)}(x) = T_{d(x)}(x).
$$

> **Proposition 4 (what we would actually be doing).** In the $\varepsilon\to 0$ limit,
> multi-teacher KD to a task-blind student is *exactly equivalent* to single-teacher KD from the
> **glued teacher**
> $$T_{\mathrm{glue}}(x) \;:=\; T_{d(x)}(x),$$
> the piecewise function that applies whichever specialist matches the (unambiguously
> identifiable) degradation. There is no mixing, no averaging, no routing subtlety, and **no
> marginalisation effect at all**. The entire change in the training signal is the change in the
> *accuracy of the target function*, from $T_{\mathrm{aio}}$ to $T_{\mathrm{glue}}$.

This reframes the whole question. The honest form of the proposal is not "recover the information
the all-in-one teacher marginalised away" — that information is worth $\mathbb{E}[V]\approx 0$. It
is **"use a more accurate teacher on each task"**, and its size is the measured specialist
advantage, which `reports/checkpoint_audit.md` already flags as confounded by exposure (dehaze is
the only task with repeat $\times 1$ in AdaIR's mixture while derain is repeated $\times 120$; the
dehaze specialist trained at 9,017 steps/epoch against the all-in-one's 4,338).

---

## 6. From teacher-target quality to student dB

A student is **not** bounded by its teacher — we have measured it exceeding one. Define the
**absorption coefficient**: the fraction of a teacher-to-student PSNR gap that KD closes, paired
at the same seed (measured):

$$
\kappa_{\mathrm{dehaze}} = 1.12,\qquad \kappa_{\mathrm{denoise}} \approx 0.35,\qquad \kappa_{\mathrm{derain}} \approx 0.11 .
$$

**Linear-response assumption (A7).** Assume the same fraction applies to a *change* in the
target's own accuracy:

$$
\boxed{\;\Delta\mathrm{PSNR}^{\mathrm{student}}(d) \;\approx\; \kappa_d \cdot \big[\mathrm{PSNR}(T_d) - \mathrm{PSNR}(T_{\mathrm{aio}})\big]\;}
\tag{6.1}
$$

(A7) is the weakest link in the whole chain and must be labelled as such. $\kappa$ was estimated
against the *existing* teacher gap, not against a perturbation of the target; and
$\kappa_{\mathrm{dehaze}}=1.12$ is a ratio whose denominator is tiny (teacher 30.0719 vs student
30.006 — a 0.066 dB gap), so it is numerically unstable and should be read as
"$\kappa_{\mathrm{dehaze}} \in [0.75, 1.15]$, i.e. dehaze absorbs nearly all of it", not as 1.12.

---

## 7. Where the real teachers violate the assumptions

### 7.1 The teacher was trained under L1, not MSE — (A1) fails structurally

`third_party/AdaIR/train.py:21`:

```python
self.loss_fn = nn.L1Loss()
```

L1 is minimised pixelwise by the **conditional median**, not the conditional mean. The tower
property (2.1) is a statement about means and **has no median analogue**: the median of a mixture
is not the mixture of the medians. Consequently:

* The exact identities (3.2), (3.4), (3.6) do **not** hold for AdaIR's teachers as stated. They
  describe the MSE-idealised object we are using as a reference model, not the checkpoints.
* The **collapse limit survives intact** (§4.4): a mixture with $\varepsilon = 0$ *is* the single
  component, so mixture-median $=$ component-median exactly, and the $O(\varepsilon)$ rate holds
  for medians via the TV bound (4.2). The load-bearing conclusion is loss-agnostic.
* Our own KD term is Charbonnier (`src/losses/reconstruction.py`, applied at
  `src/train/trainer.py:817` as `loss + kd_weight * criterion(pred, soft)`), a smoothed L1. So
  Proposition 1's exact bias–variance split (5.1) is also an idealisation on our side. The
  Charbonnier analogue is a triangle-inequality bound rather than an equality:
  $\big|\mathcal{L}^{\mathrm{Ch}}_{\mathrm{multi}}(f) - \mathcal{L}^{\mathrm{Ch}}_{\mathrm{single}}(f)\big|
  \le \mathbb{E}\big\|T_{d}(x)-T_{\mathrm{aio}}(x)\big\|_1$,
  which is again $O(\varepsilon)$ in the ideal case and is directly measurable in the real case.

**Verdict:** report (3.2)/(3.6) as the idealised identity and as the *design basis for the
measurement*, never as a claim about `adair3d`. The measurement in §8 stays valid regardless,
because it measures $\|T_{\mathrm{aio}} - T_d\|$ directly rather than assuming it equals $G_d$.

### 7.2 Teachers are not Bayes rules — the $b$ terms dominate

`adair3d` scores 31.2534 / 38.6412 / 30.0719 dB on `bsd68` / `rain100L` / `sots_clean`. These are
nowhere near any information-theoretic limit at $\sigma=50$. Approximation, estimation and
optimisation error are large, so in (5.2) the term $b_{\mathrm{aio}}-b_d$ is expected to
*dominate* $\Delta_d$. This is not a small correction; it is the leading term. It is also why a
raw measurement of $\|T_{\mathrm{aio}}-T_d\|$ is an **upper bound on an upper bound** for the
conditioning channel, and why the $\varepsilon$-route in §8.3 is needed to bound that channel
tightly.

### 7.3 The specialists were trained on different corpora — (A2) fails

`reports/checkpoint_audit.md`: epochs 49/149/49 vs the all-in-one's 149; steps-per-epoch
9,017 / 5,337 / 3,000 vs 4,338. Different steps-per-epoch implies different training-set sizes.
So $T_{\mathrm{denoise}}$ approximates
$\mathbb{E}[y \mid x, d, \text{corpus}_{\mathrm{denoise}}]$ — a conditional over a *different*
joint. The measured specialist advantage (+0.732 dehaze, +0.24–0.31 denoise/derain) therefore
mixes specialisation with exposure and the two cannot be separated from these artifacts. Any
conclusion must carry this.

### 7.4 The all-in-one prior is severely imbalanced — (A3) fails

From `utils/dataset_utils.py`: derain repeated $\times 120$, denoise $\times 3$ per $\sigma$ over
three $\sigma$ streams, dehaze $\times 1$, with no per-batch balancing (a flat concatenation at
`:155-168`). So $\pi$ is far from uniform, and far from *our* sampler's balanced mix.

Notably, the theory says this **does not** act through the marginalisation term: a mismatched
$\pi$ shifts $\bar m$ toward the over-represented component *only where the posterior is
ambiguous*, i.e. it is $\varepsilon$-gated by (4.1), and $\varepsilon \approx 0$. So the
$\times 120$ imbalance must be hurting the teacher through **capacity and optimisation
allocation** (the network spends its parameters and its gradient steps on derain), not through
Bayesian hedging. That is a testable distinction and it predicts which way the §8 measurement will
come out: large disagreement on dehaze that is *not* accompanied by posterior ambiguity.

### 7.5 The frequency module is inert

The released AdaIR checkpoint's frequency mask floors to zero and the module computes
`torch.abs()`. Nothing in this derivation uses it, and nothing should.

### 7.6 Minor: clipping, quantisation, and PSNR is not MSE

* `src/data/degradations.py` casts to `uint8`; the metric clips to $[0,1]$. Both are nonlinear and
  only approximately preserve conditional-mean identities. Measured effect of the cast:
  +0.0033 dB — negligible.
* **PSNR is a per-image average of a log**, not a log of an average (`reports/eval_conventions.md`;
  `AverageMeter` over per-image PSNR). By Jensen,
  $\mathbb{E}[10\log_{10}(1/\mathrm{MSE}_i)] \ge 10\log_{10}(1/\mathbb{E}[\mathrm{MSE}_i])$, so a
  dB ceiling computed from aggregate MSE is **not** the same number as one computed per image.
  §8 specifies per-image throughout; on heavy-tailed sets this is worth tenths of a dB.

---

## 8. The measurable prediction — exactly what to compute

All measurements on the **leak-free** sets only: `test/denoise/bsd68` (68), `test/derain/rain100L`
(100), `test/dehaze/sots_clean`. Degradations synthesised with `seed_mode="filename"`, AdaIR's
`[0,1]` float RGB convention, no border crop, no `uint8` round-trip — i.e. exactly the harness in
`src/eval/evaluate.py` with `ADAIR_DEFAULT`.

### 8.1 Primitives (per image $i$, per task $d$)

For each test image with clean $y_i$ and degraded $x_i$:

| symbol | definition | note |
|---|---|---|
| $A_i = T_{\mathrm{aio}}(x_i)$ | all-in-one output | `adair3d.ckpt` |
| $S_i = T_d(x_i)$ | matching specialist output | `adair-single-<d>.ckpt` |
| $e_i^2 = \mathrm{MSE}(A_i, y_i)$ | all-in-one error | |
| $s_i^2 = \mathrm{MSE}(S_i, y_i)$ | specialist error | |
| $\delta_i^2 = \mathrm{MSE}(A_i, S_i)$ | **teacher disagreement** | the headline quantity |

MSE means the mean over all $3HW$ entries, after the same clip as the metric. Store all four
per-image arrays; do not collapse them early.

### 8.2 Derived statistics

**(Q1) Disagreement in dB** — a scale-free read of "how different are the two targets at all":

$$\mathrm{PSNR}_{\mathrm{dis}}(d) \;=\; \frac{1}{N}\sum_i 10\log_{10}\!\frac{1}{\delta_i^2}.$$

A high value means the two teachers are nearly the same function on that task.

**(Q2) Test of the ideal identity (3.6).**

$$\rho_d \;=\; \frac{\overline{\delta^2}}{\overline{e^2} - \overline{s^2}}\qquad\text{(set means, not a mean of per-image ratios).}$$

* $\rho_d \approx 1$: the disagreement *is* the ambiguity — the marginalisation story is right.
* $\rho_d \gg 1$: the teachers differ in ways that **do not improve accuracy** — the disagreement
  is teacher error / protocol, and the multi-teacher target is *noisier*, not better.
* $\rho_d < 0$ (specialist worse on that task): the premise fails outright for that task.

**Prediction: $\rho_d \gg 1$ on all three tasks**, most extremely on derain (smallest specialist
advantage, smallest $\varepsilon$).

**(Q3-A) Conditioning ceiling, disagreement route.** If *all* disagreement were ambiguity, the
best task-conditioned restorer's residual on image $i$ would be $e_i^2 - \delta_i^2$, so

$$
\boxed{\;C_A(d) \;=\; \frac{1}{N}\sum_i 10\log_{10}\!\frac{e_i^2}{\max\!\big(e_i^2-\delta_i^2,\ \tau\big)},\qquad \tau = 10^{-10}. \;}
$$

**Report $\#\{i : \delta_i^2 \ge e_i^2\}$ as an explicit violation count.** A nonzero count is
itself a result: it means the two teachers disagree with each other more than the all-in-one
teacher disagrees with ground truth, which is impossible under the ideal theory and is direct
evidence that $b_{\mathrm{aio}}-b_d$ dominates. Do **not** silently clip.

$C_A$ is an *upper bound on an upper bound* (§7.2). It is not a prediction of gain.

**(Q3-B) Teacher-substitution scale.**

$$C_B(d) \;=\; \mathrm{PSNR}(T_d) - \mathrm{PSNR}(T_{\mathrm{aio}}) \quad\text{on the same set, per-image averaged.}$$

Already measured: +0.732 (dehaze), +0.24 to +0.31 (denoise, derain).

**The key diagnostic: under the ideal theory $C_A = C_B$ exactly** (both equal
$10\log_{10}\!\big(R_{\mathrm{aio}}/(R_{\mathrm{aio}}-G_d)\big)$ by (3.6)). Therefore

$$
\boxed{\;C_A(d) - C_B(d) \;=\; \text{the part of the teacher disagreement that is NOT the conditioning effect.}\;}
$$

Report this difference per task. It is the single most informative number in the study.

### 8.3 The tight bound on the conditioning channel — the $\varepsilon$ route

$C_A$ is loose because it charges all of $b_{\mathrm{aio}}-b_d$ to ambiguity. Bound the ambiguity
directly with (4.1).

**Step 1 — estimate $\varepsilon$.** Fit a cheap degradation classifier on *training-set* degraded
patches and evaluate its top-1 error on the three test sets' degraded inputs. Two acceptable
forms; report both if cheap:

* a logistic / small-MLP probe on hand features (noise-level estimate via MAD of a high-pass
  residual; dark-channel mean; oriented-gradient anisotropy) — interpretable, near-zero cost;
* the existing `src/models/degradation_head.py` logits from a trained student, read as
  $\hat p(d\mid x)$ — but note this is a *student's* posterior, not the Bayes posterior, so it
  over-states $\varepsilon$, which is the safe direction for a ceiling.

Report $\hat\varepsilon_i = 1 - \hat p(d_{\mathrm{true}} \mid x_i)$ per image, and the mean.

**Step 2 — estimate $\mathrm{diam}$ by cross-applying specialists.** For each task-$d$ input, also
run the two *wrong* specialists and record

$$D_i^2 \;=\; \max_{d' \neq d}\ \mathrm{MSE}\big(T_{d'}(x_i),\, T_d(x_i)\big).$$

This is deliberately out-of-distribution use of a specialist; it is valid **only** as a diameter
proxy for the bound (4.1) and must not be reported as a restoration result.

**Step 3 — the tight ceiling.**

$$
\boxed{\;C_\varepsilon(d) \;=\; \frac{1}{N}\sum_i 10\log_{10}\!\frac{e_i^2}{\max\!\big(e_i^2 - \hat\varepsilon_i D_i^2,\ \tau\big)}\;}
$$

**Prediction: $C_\varepsilon(d) \ll C_A(d)$ and $C_\varepsilon(d) \ll C_B(d)$ on all three tasks,
with $C_\varepsilon \lesssim 0.05$ dB.** If that holds, the conditioning channel is empty and
Proposition 3 says the multi-teacher idea, *as an information argument*, is dead — whatever else
the specialists may be good for.

### 8.4 Also measure on the training distribution

$C_A, C_B, C_\varepsilon$ on the test sets predict *reported* dB. But what the student actually
learns from is the disagreement on the **training** distribution. Repeat §8.1 on a few thousand
random training patches (same `patch_size: 128`, same mixed-task sampler) and report the same
statistics. A large test/train divergence in $\rho_d$ would itself be a finding about where the
specialists' surplus lives.

---

## 9. Numerical predictions

### 9.1 The linearised dB budget

For $\delta^2 \ll e^2$,

$$
\Delta\mathrm{PSNR} \;=\; 10\log_{10}\!\frac{e^2}{e^2-\delta^2} \;\approx\; \frac{10}{\ln 10}\cdot\frac{\delta^2}{e^2} \;=\; 4.343\,\frac{\delta^2}{e^2}.
$$

**Rule of thumb: 1% of relative disagreement energy is worth at most 0.043 dB.**

Nominal all-in-one residuals from the reference numbers (nominal only — this inverts a
mean-of-logs, §7.6): $e^2_{\mathrm{denoise}} = 7.493\times10^{-4}$,
$e^2_{\mathrm{derain}} = 1.368\times10^{-4}$, $e^2_{\mathrm{dehaze}} = 9.836\times10^{-4}$.

### 9.2 Predicted student gain (linear response, A7)

$\Delta\mathrm{PSNR}^{\mathrm{student}}(d) \approx \kappa_d \cdot C_B(d)$:

| task | $C_B$ (measured, confounded) | $\kappa_d$ | **predicted student gain** |
|---|---:|---:|---:|
| dehaze  | +0.732 | 0.75 – 1.15 | **+0.55 to +0.84 dB** |
| denoise | +0.24 to +0.31 | 0.35 | **+0.08 to +0.11 dB** |
| derain  | +0.24 to +0.31 | 0.11 | **+0.026 to +0.034 dB** |

### 9.3 Are these detectable? Power calculation

The reproducibility floors are stated as typical $|d|$ for same-seed reruns. The reported
$\mathrm{CV}(|d|) = 0.756$ matches a half-normal *exactly* ($\sqrt{\pi/2-1} = 0.7555$), which
confirms the floors are $\mathbb{E}|d|$ of a zero-mean Gaussian; the underlying paired-difference
SD is therefore $\sigma = \mathrm{floor}/\sqrt{2/\pi} = 1.2533\times\mathrm{floor}$. Using the
51k–69k window (nearest to our 90k schedules; extrapolation noted):

| task | floor (51–69k) | $\sigma$ | MDE at $n{=}3$ paired seeds | predicted gain | detectable? |
|---|---:|---:|---:|---:|:--|
| dehaze  | 0.203 | 0.254 | 0.411 | 0.55 – 0.84 | **yes** |
| denoise | 0.066 | 0.083 | 0.134 | 0.08 – 0.11 | **no** |
| derain  | 0.108 | 0.135 | 0.219 | 0.026 – 0.034 | **no** |

(MDE $= (z_{0.975}+z_{0.80})\,\sigma/\sqrt{n} = 2.80\,\sigma/\sqrt{n}$, paired at seed.)

Seeds required at 80% power, $\alpha = 0.05$ two-sided, $n = 7.85\,\sigma^2/\delta^2$:

* **dehaze: 2 seeds.**
* **denoise: ~8 seeds.**
* **derain: ~160 seeds.** Not a realistic experiment.

> **Consequence for experiment design.** At our standard 3 seeds, a multi-teacher arm can only
> return an interpretable answer on **dehaze**. A null on denoise or derain at 3 seeds would be
> *uninformative*, not evidence of absence — and must never be written up as a negative result.

### 9.4 The go/no-go threshold, stated as a measurement

Invert §9.2–9.3: the disagreement needed for the predicted gain to reach the $n{=}3$ MDE is
$\delta^2/e^2 = 1 - 10^{-\mathrm{MDE}/(10\kappa_d)}$, i.e.

| task | required $\delta^2/e^2$ | required RMS disagreement | in 0–255 grey levels |
|---|---:|---:|---:|
| denoise | 0.084 | $7.9\times10^{-3}$ | **2.0 / 255** |
| derain  | 0.368 | $7.1\times10^{-3}$ | **1.8 / 255** |
| dehaze  | 0.081 | $8.9\times10^{-3}$ | **2.3 / 255** |

> **Single-sentence pre-registration.** *If the all-in-one teacher and the matching specialist
> disagree by less than about **2 grey levels RMS** on a task's clean test set, multi-teacher KD
> cannot produce a detectable gain on that task at 3 seeds, and the arm should not be run.*

Note derain's required ratio (0.368) is far outside the linear regime, which is why the exact log
form is used in the table rather than the 4.343 approximation.

---

## 10. Summary

1. **The identity.** Under MSE-optimal teachers,
   $\mathbb{E}_{(x,d)}\|T^\star_{\mathrm{aio}}(x)-T^\star_d(x)\|^2 = \mathbb{E}_x[V(x)]$ with
   $V(x) = \operatorname{tr}\operatorname{Var}_{d\sim p(\cdot\mid x)}(m_d(x))$ — the
   between-degradation component of the law of total variance,
   $\mathbb{E}[V] = \mathbb{E}\operatorname{tr}\operatorname{Var}(y\mid x)
   - \mathbb{E}\operatorname{tr}\operatorname{Var}(y\mid x,d)$. Equivalently, per task,
   $R_{\mathrm{aio}}(d) = R_{\mathrm{spec}}(d) + G_d$.

2. **The collapse.** $V(x) \le \varepsilon(x)\,\mathrm{diam}(x)^2$ with
   $\varepsilon(x) = 1-\max_d p(d\mid x)$. Identifiable degradation ⇒ the ambiguity is zero and the
   two ideal targets are *the same function*. This holds for L1 and Charbonnier too, via
   $\mathrm{TV}(p(y\mid x), p(y\mid x,d)) \le \varepsilon(x)$.

3. **The condition for improvement.** Strict improvement requires **both** (C1) $\mathbb{E}[V]>0$
   and (C2) a student class that can represent the conditioning. These are in tension: large
   $\varepsilon$ makes (C2) hard, small $\varepsilon$ makes (C1) empty. Our protocol (AWGN vs
   Rain100L streaks vs OTS haze) sits firmly in the small-$\varepsilon$ corner.

4. **The upper bound.** $\mathbb{E}[V]$ upper-bounds *any* benefit attributable to the
   specialist/all-in-one distinction under ideal teachers (Prop. 3). For a **task-blind** student
   under squared loss the benefit is not merely bounded but exactly **zero** (Prop. 1): the
   multi-teacher objective has the same minimiser and differs only by the constant $\mathbb{E}[V]$
   plus extra gradient variance.

5. **What we would actually be doing.** With real (non-Bayes) teachers and $\varepsilon\to0$,
   multi-teacher KD is *identical* to single-teacher KD from the glued teacher
   $T_{\mathrm{glue}}(x) = T_{d(x)}(x)$ (Prop. 4). The entire effect is **teacher accuracy**, not
   marginalisation — and that accuracy difference is exactly the confounded specialist advantage
   in `reports/checkpoint_audit.md`. The honest framing of the proposal is *"use a better teacher
   per task"*, and it needs no multi-teacher theory to justify it.

6. **What to measure.** Per task, per image, on `bsd68`/`rain100L`/`sots_clean`:
   $e_i^2 = \mathrm{MSE}(T_{\mathrm{aio}}(x_i), y_i)$, $s_i^2 = \mathrm{MSE}(T_d(x_i), y_i)$,
   $\delta_i^2 = \mathrm{MSE}(T_{\mathrm{aio}}(x_i), T_d(x_i))$. Then $\rho_d$, $C_A$, $C_B$,
   $C_A - C_B$, and — for the tight bound — $\hat\varepsilon_i$ from a degradation classifier and
   $D_i^2$ from cross-applied specialists, giving $C_\varepsilon$.

7. **Predictions.** $\rho_d \gg 1$; $C_\varepsilon \lesssim 0.05$ dB on all tasks; $C_A \gg C_B$
   with a nonzero count of images where $\delta_i^2 \ge e_i^2$. Student gain $\approx \kappa_d C_B$:
   **+0.55 to +0.84 dB dehaze, +0.08 to +0.11 denoise, +0.03 derain** — of which only dehaze is
   detectable at 3 seeds (needs 2; denoise needs 8; derain needs 160).

8. **Recommendation implied by the theory.** Do not build multi-teacher routing infrastructure.
   If the §8 measurement shows a large dehaze disagreement, the cheap decisive experiment is a
   **single-variable dehaze arm**: keep everything in `configs/train/s11_w24_kd.yaml` fixed and
   swap only the KD target for the dehaze specialist on dehaze samples (the machinery already
   exists — `distill.teacher_task` plus the `distill.kd_tasks` sample-masking path at
   `src/train/trainer.py:800-816`). That tests the *teacher-quality* hypothesis, which is the only
   live one, at the cost of one arm.

---

## 11. What does NOT follow

* **It does not follow that multi-teacher KD is useless in general.** The result is conditional on
  $\varepsilon \approx 0$. On a protocol with genuinely confusable degradations (mild JPEG vs mild
  blur, low-light vs haze, compound/mixed degradations), (C1) can be satisfied and the term is
  real. Our conclusion is about *this* three-degradation protocol.
* **It does not follow that the specialist advantage is fake.** +0.732 dB on dehaze may be
  entirely real. The claim is narrower: it is **not** a marginalisation effect, so it must not be
  explained by "the all-in-one teacher had to hedge". It is teacher quality and/or exposure, and
  `reports/checkpoint_audit.md` shows we cannot separate those from the released artifacts.
* **It does not follow that the student would gain $\kappa_d C_B$.** (A7) is a linear-response
  extrapolation of $\kappa$ measured against a different quantity, and $\kappa_{\mathrm{dehaze}}$
  is a ratio with a 0.066 dB denominator. Treat §9.2 as an order of magnitude.
* **A null result at 3 seeds is not evidence of absence** on denoise or derain — §9.3 shows both
  are underpowered by factors of ~3 and ~50. Only dehaze can be concluded from a 3-seed arm.
* **The identities in §3 are not claims about `adair3d`.** They are exact for MSE-optimal teachers
  on a common law. AdaIR trains under L1, on task-specific corpora, with a
  $\times120/\times3/\times1$ prior. §8 is designed to measure the real quantity rather than to
  assume the identity.
* **Nothing here depends on AdaIR's frequency module**, which is inert in the released checkpoint.
* **This says nothing about feature-level KD.** The analysis is for response distillation on the
  output. `distill.feat_weight` targets `latent_pre`, an internal representation whose
  specialist-vs-all-in-one relationship has no conditional-mean interpretation at all. If a
  multi-teacher feature term is ever considered, it needs its own derivation.

---

## 12. Relationship to `transfer_efficiency.md` (same directory)

That document attacks the same decision from the **empirical** side: it estimates the absorption
coefficient $\kappa_d$ from the run archive and predicts what a stronger per-task teacher buys.
This document supplies the **information-theoretic** side: it shows that the *conditioning*
channel is worth $\mathbb{E}[V] \approx 0$, so $\kappa_d \cdot C_B(d)$ — the teacher-quality
channel — is the *only* channel, and $\kappa$ is therefore the parameter the whole decision turns
on. The two should be read together; $\kappa_d$ is the shared quantity and should not be
estimated twice with different conventions. Where the two disagree numerically, the run-archive
estimate of $\kappa$ supersedes the values quoted in §6 here.
