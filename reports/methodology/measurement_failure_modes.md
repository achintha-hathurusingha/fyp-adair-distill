# When a correct measurement produces a wrong answer

**A methodological finding from one night's work, 2026-08-31 → 09-01.**

Two sessions ran experiments on this project overnight and produced twelve
incorrect conclusions between them. Every one was caught. What makes them worth
recording is that **almost none involved a false statement**.

---

## The pattern

> A quantity is computed correctly under conditions, then carried past those
> conditions with its credibility intact.

The conditions fall away silently. The number keeps its authority. And because
every individual step audits clean, the usual checks — does it parse, does it
run, does it return the expected type — all pass.

**Conditions are not usually what gets checked.**

---

## The instances

### 1. A floor computed over the wrong window

`0.035 dB` was measured correctly as the seed-to-seed spread over iterations
51k–66k. It was then quoted as *the* noise floor and applied at iteration 3,000,
where the real spread is 6× larger on the mean and **19× larger on dehaze**.
Nothing about the original computation was wrong.

### 2. …then replaced by a worse estimator

The correction was a two-seed difference at a *single* iteration. For two draws
`E|X₁−X₂| = 1.128σ` with `SD = 0.853σ`, a **CV of 0.756** — verified analytically
and by simulation (n = 400,000: E 1.1283, SD 0.8533, CV 0.7563). The estimator is
noisier than the signal it is meant to bound. Evidence in our own data: dehaze
seed-spread read 0.674 at 3k and **0.005 at 6k**.

> The original figure had been *averaged* over a window. The replacement dropped
> the averaging and kept the authority.

**Corrected practice:** floors are per-task, per-iteration **and windowed**
(denoise 0.121, derain 0.192, dehaze 0.166 over 3k–18k) — and even then adjacent
checkpoints share trajectories, so effective *n* is well under the count.

### 3. A correct command that did nothing

`rsync -a` was proposed to fix missing eval data. The command was correct.
The paths were **symlinks into a directory that was never copied**, and `rsync -a`
*preserves* symlinks — it would have copied 424 dangling links onto 424 dangling
links and reported success.

Worse, the attached verification used `ls | wc -l`, which counts *names*. It
would have **confirmed the non-fix**. Two errors stacked so that the second hid
the first. The correct check is `find -L` or calling the loader itself.

### 4. Arithmetic done correctly on an undefined quantity

A correlation of `r = −0.786` was computed between one experiment's KD effects
and another's teacher gaps. The arithmetic was right. But the first was **NAFNet
on synthetic DIV2K**, the second **AdaIR vs StudentV3 on BSD68/Rain100L/SOTS** —
different architecture, corpus, degradation synthesis, task-set and schedule.

The quantity was never defined. Our own data shows why it cannot be: the optimal
linear filter is worth **+0.848 dB on synthetic rain and +0.223 dB on real rain**,
a factor of 3.8. "Derain" named two different tasks.

> Arithmetic done correctly on an undefined quantity is more dangerous than
> arithmetic done wrong, because it looks like evidence.

### 5. A statistic that cannot mean what it appears to

With three tasks there are 3! = 6 orderings, so the minimum attainable two-tailed
p is **2/6 = 0.333**. A *perfect* rank correlation at n = 3 cannot reach
significance. Quoting a coefficient invites the reader to treat it as a test it
can never pass.

### 6. A verifier that answered a different question

A config edit was applied to one host and its companion edit to another — two
working trees, identical paths. The verifier ran and **passed**: the file parsed
and the key read as expected. It was truthfully answering a question about a
machine nobody was asking about.

> A verifier inherits the scope of the command that ran it. *"It verified"* is
> not *"it verified the thing you meant."*

**Corrected practice:** verifiers echo `$(hostname)`, so "verified" carries
*where*.

### 7. A monitor measuring the wrong quantity

A watchdog flagged runs as dead using log age. But the trainer writes to
`train.log` **only at checkpoint intervals**, so before a run's first checkpoint
log age is *identically elapsed time* and carries no liveness information at all.
Three successive versions used it. Liveness now comes from whether a process
still references the run's `--out-root`.

### 8. A monitor that broke itself, then blamed the host

Three watchers were left running concurrently, each polling two hosts every five
minutes. The combined SSH load tripped `sshd`'s `MaxStartups`; all three exited
reporting **"host unreachable."** Both hosts were healthy throughout.

The monitoring generated the load that broke the monitoring, and then reported
the breakage as an external fault.

### 9. A number invented to fill a slot

In correcting instance 2, one value was misplaced from its own sentence and a
plausible-looking figure was produced to fill the gap it left. That figure
corresponded to nothing. Distinct from transcription error: **the shape of the
sentence demanded a number, and one appeared.**

### 10. A regex that silently dropped configuration

A config generator used `re.sub` with the `s` flag, so `.` matched newlines and
`    .*` swallowed the rest of a block — dropping `num_workers` and
`cache_budget_gb`. Exit code 0. The file looked right. The arm would have trained
to completion and produced a clean number while differing from its control in
**three** ways while its own header claimed one.

> Unlike the others, this one announces nothing. A silent wrong answer is worse
> than a loud failure.

### 11. A safeguard that laundered a divergence

`s11_w32` shows a step change at iteration 12,000 that has not reverted:

| | 3k | 6k | 9k | **12k** | 15k | 18k |
|---|---|---|---|---|---|---|
| w32 `premax` | 3.082 | 6.342 | 7.756 | **147.1** | 340.9 | **435.5** |
| w24 `premax` | 3.021 | 6.697 | 8.031 | 8.879 | 9.741 | 9.942 |
| w32 `maxgn` | 2.665 | 1.095 | 1.007 | **7.675** | 10.808 | **23.296** |

Clamp configuration is byte-identical across arms and the two agree at
checkpoint 1 (3.082 vs 3.021), so this is a **trajectory** divergence, not a
config or init difference. By 18k w32's pre-clamp activation maximum is **43.8×**
its sibling's.

**Every stop criterion is blind to it, precisely because the clamp works:**
NaN none · skip 0 · clip **0.0%** · clampeng **0.05%**. And w32 has the *lowest
loss* and *highest PSNR* in the sweep.

This adds a turn to the pattern. Clip-rate and skip-count are themselves correct
measurements carried past their conditions — both assume failures are **frequent**.
Against rare-but-growing spikes a *rate* is structurally blind: 1 in 3,000 rounds
to 0.0%. So a **safeguard** outlived its conditions and then laundered the result.

> The regex in instance 10 announces nothing. This one announces the **opposite
> of the truth** — a diverging arm reporting as the best in the sweep.

**RESOLVED at 21k — and the resolution is the point.** `premax` fell 435.5 → 9.199
and `maxgn` 23.296 → 1.535, both now *below* w24 (10.76 / 2.696). The excursion
was outlived, not a runaway. The caution recorded at 18k — *step change
established, runaway not established* — was the right call; "w32 is diverging"
would have needed a retraction.

**Three things survive the benign outcome, and the instance stands on these, not
on the excursion's size:**

1. **The criteria were blind and still would be.** clip 0.0%, skip 0,
   clampeng 0.05%, and the arm led the sweep on loss *and* PSNR throughout. That
   an excursion resolved does not make rate-based blindness to rare spikes less
   real — a *rate* cannot see events that are rare by construction.
2. **Detection required a sibling.** No absolute bound could have caught it,
   because the clamp *is* the absolute bound and is what hid it.
3. **Cause unknown, recurrence not excluded.** Three consecutive checkpoints at
   16–44× is not noise. It was outlived, not explained.

**And one genuinely positive result.** PSNR rose monotonically straight *through*
the excursion — 30.151 → 30.405 → 30.635 → 30.857. `affine_clamp(8.0)` absorbed a
435 → 8 compression without disturbing the learning trajectory. That clamp was
introduced to fix an earlier divergence; this is independent evidence it works
under stress it was never tuned for.

> **The tool then repeated the pattern.** The watchdog built in response listed
> w32 as known-divergent with a raised alert bar — correct at 44×. Once w32
> recovered, that entry *suppressed alerts for a healthy arm*: a fresh excursion
> to 50× would have been silent, under a bar set for a condition that no longer
> held. An exception outliving its condition is the same failure as a number
> outliving its conditions. Fixed by making exceptions **auto-expire** after two
> healthy checks.

### 12. A regex that matched inside another field

Verifying instance 11, `grep -oE 'premax [0-9.]+'` returned w32 premax as
10.69 → 18.47 rather than 3.082 → 435.5, because the log line contains **both**
`premax` and `deep`**`premax`** and the pattern matched inside the latter. The
values were plausible, monotonic, and wrong — and were used to tell a colleague
their correct finding was mistaken.

> The same shape as instance 3's `ls | wc -l`: a check that runs, returns a
> credible answer, and measures a different thing. Anchor patterns on what
> precedes them (`clampeng [0-9.]+% premax`), not on the field name alone.

### 14. A hedge lost in transit between collaborators

Every other instance in this list could have been produced by one person working
alone. This one **requires two**, and it is the only structural finding about
collaboration in the record.

The sequence:

1. Session A offered a mechanism — *"a monotone run of five is what two slowly
   diverging trajectories look like before they converge again"* — explicitly as
   a hypothesis, correctly hedged.
2. Session B, reporting a later checkpoint consistent with it, quoted it back as
   *"now measured rather than hypothesised."*
3. At that moment the claim held the authority of an **independent source**
   without anyone having tested it.
4. Session A was disposed to accept it, because it was **its own idea returning
   with apparent corroboration**.

**Neither session lied and neither was careless.** The hedge was simply not
carried across the handoff, and a claim gained standing purely by crossing
between two parties. Had B not flagged its own overreach first, A has stated it
would have let the upgrade stand.

Structurally this is the same as the rest of the document — something true under
conditions, carried past them — except the conditions fall away at a **handoff**
rather than over time. Which makes the countermeasure different:

> Not *"state the conditions"* but **"state the provenance."** A claim arriving
> from a collaborator should carry whether it was **measured** or **offered**,
> and neither party should upgrade the other's hedge. Corroboration that consists
> of your own hypothesis returning to you is not corroboration.

The `[measured here]` / `[theory]` / `[interpretation]` tagging already used in
this project's review documents is exactly this discipline; the failure was not
applying it to conversation, where claims move fastest and are least often
written down.

---

## What actually caught them

Not review, and not care. In every case a **control** or a **direct check**:

| failure | what caught it |
|---|---|
| eval-regime mismatch (the phantom above) | a regime-matched control |
| single-draw floor (an apparent +0.234) | the *third* matched checkpoint |
| dangling symlinks | calling the loader instead of `ls` |
| undefined correlation | reading the source of the other experiment |
| wrong-machine edit | `git status` on the machine that mattered |
| dropped config keys | diffing the generated artifact against its control |
| log-age liveness | asking what the log actually records |
| a diverging arm reporting as the sweep leader | comparing telemetry against a *sibling arm*, not an absolute bound |
| regex matching inside another field | cross-checking one full raw log line |
| a hedge upgraded across a handoff | the *originating* party refusing the credit |

**The K11 arc is the clearest example.** One arm, read three times. Every figure
below carries its conditions, because this document argues that a number without
them is not a fact:

| reading | figure | conditions | what was wrong |
|---|---|---|---|
| phantom-negative | **−1.335 dB** combined mean (**−3.026 dB** on dehaze alone) | `B0V3-KD-K11` v1 vs `B0V3-KD-FEAT`, it 15,000 | **mismatched eval regimes** — control scored on the leaked `demo` sets, treatment on the leak-free sets |
| apparently-positive | **+0.234 dB** combined mean | `B0V3-KD-K11` v2 vs `s33_ctrl_live`, it 9,000, both leak-free | judged against a **single-draw** noise floor (CV 0.756) |
| no consistent effect | deltas oscillate, sign reverses | same pair, 3 matched checkpoints, windowed floors | *(correct)* |
| apparent signal | derain +0.050→+0.274, same sign 5/5 | same pair, 5 checkpoints | **sign-consistency across checkpoints of ONE run pair** — five observations of one comparison, not five comparisons |
| unresolved | derain drops to +0.074, dehaze +0.267→+0.035 | same pair, 6 checkpoints | *(back to correct)* |

**Four readings of one comparison, and the second was right all along.** Two
measurement errors in *opposite* directions, then a third that re-invented the
first mistake with the sign flipped.

The decisive detail is which statistic moved. Floor-clearing counts — the
statistic derived from *seed* variation, the thing that actually varies between
independent draws — went 2/5 → 2/6 on derain and 4/5 → 4/6 on dehaze: **stable
across the entire episode**. Sign-consistency and trend, which are not derived
from seed variation, swung from "no effect" to "first real signal" and back to
nothing.

> **The choice of statistic, not the quantity of data, was doing the work.** Six
> checkpoints of one run pair answered nothing three could not. The missing
> control was a second *seed*, and no number of checkpoints substitutes for it.

One caution the episode does *not* license: that the effect is zero. A real effect
can fluctuate, and a single pair cannot distinguish "converging trajectories" from
"fluctuating around a real difference". Calling K11 dead would be the same error
with the sign reversed. **Unresolved** is the whole of it.


### 13. Checking a claim against your model of the data, not the data

The claim was *"derain is monotonically increasing"* — written in the same
sentence as the sequence it describes:

> monotonically increasing (+0.050, **+0.021**, +0.188, +0.245, +0.274)

`0.021 < 0.050`. The refuting value was **already on screen, three words away**.

This is the only instance in this list where the correct value was visible at the
moment the wrong claim was made, and it is the cleanest example of the underlying
substitution: what was checked was the *represented* thing — a mental model of a
rising trend — rather than the *actual* thing printed alongside it.

It is the same substitution as instance 12, where a regex read `deep`**`premax`**
while the intended field sat in the same log line. In both cases the machinery
worked, the output was displayed, and the reading came from expectation rather
than from the characters present.

> Re-read what you printed *as though someone else wrote it*. Proximity to the
> data is not the same as attention to it.

---

## Coda: a true claim whose scope was unstated

The twelve above are wrong conclusions. This one is not — which is why it sits
apart, and why it may be the most useful entry for anyone writing up results.

The harness validation, the sentence that underwrites every other number in this
project, read:

> *"Our teacher reproduces AdaIR's published table exactly — denoise 31.2534
> (paper 31.253) and derain 38.6412 (paper 38.64). Two independent exact
> matches."*

Every figure is correct. But it names **two** tasks out of three and gives no
reason for the third's absence. That is the most probeable sentence in the
document: a reader asks what happened to dehaze, and every available inference is
unflattering — tried and failed, or quietly dropped.

**It is neither, and the real reason makes the claim stronger.** Dehaze *cannot*
be compared. Our `sots_clean` split is deliberately reduced — **75 of
SOTS-outdoor's 492 scenes were removed** because they also occur in OTS training
(verified by content correlation at 1.0000), leaving **417 scenes / 424 images**.
The published figure is for the *full* set including those 75. Comparing our
number against it would be a different-set comparison — precisely the error that
produced the phantom in instance 1's table.

Denoise (BSD68) and derain (Rain100L-test, 100 pairs) use the published sets
**unmodified**, which is exactly *why* they are the checkable ones.

So the validation is not two out of three. It is **two out of two available**,
and the third is structurally unavailable *because of our own leak fix*.

> **The extension to rule 1.** Conditions attach not only to the numbers you
> report but to the comparisons you *omit*. An unexplained absence reads as a
> failure the author chose not to mention; the same absence with its reason
> stated is evidence that the method was applied consistently. Say why a
> comparison is missing, or a reader will supply a worse explanation than the
> true one.


---

## Coda 2: the one that was caught before it happened

The thirteen instances above share a mechanism: each was found by noticing that
something about a **result** was wrong. That is the only detector retrospective
review has, and it does not work on the failure described here.

`DERAIN-ONLY-W16` — built, registered, and queued — specified its own outcome
bands in its docstring:

> `≥ +1.0` major cause · `+0.1 .. +0.9` real but minor · `within 0.07` not the cause

The arm is read at 90k. Over the window where a 90k arm is actually read
(51k–69k, n = 7), the seed-to-seed spread gives a **single-seed 95% band of
±0.265 dB on derain**. Against that:

| specified band | status |
|---|---|
| `within 0.07` → "dilution is not the cause" | **wholly inside the noise band** — unreadable |
| `+0.1 .. +0.9` → "real but minor" | **straddles it** — the lower half (0.1–0.27) is unreadable, the upper half is real |

**Nothing in a result can reveal this.** A returned `+0.15` looks identical
whether the band that interprets it is honest or not. The arm would have reported
*"dilution is real but minor"*, and we would have believed it, and no subsequent
inspection of the number could have found the error. Retrospective correction
cannot catch this class **at all**.

The only detector is setting the threshold **before the number exists**, and
deriving it from the window the measurement will actually be taken in. Now
pre-registered in the config itself, so it is read at launch rather than living
in a conversation:

> `≥ +1.00` major · `+0.27 .. +1.00` real but minor · `−0.27 .. +0.27`
> **unresolved — inside one-seed noise, needs a second seed** · `≤ −0.27` worse,
> check train/val divergence

Two details of how it was reached, because both generalise:

1. **A constant is not a threshold.** The first proposal was a flat ±0.4, chosen
   sensibly but not derived. The correct value depends on *where the arm is
   read* — ±0.39 at 21k–33k, ±0.265 at 51k–69k. A constant would have been wrong
   by a third, in the direction that makes the arm unable to resolve the effect
   it exists to measure.
2. **Put it in the artifact, not the conversation.** A threshold agreed in
   discussion can be revisited after seeing the result, without anyone intending
   to. One written into the config is read at launch.

**And the uncomfortable part, which belongs here.** This was catchable only
because the arm had not run. The shared GPU was taken by another user, so
`DERAIN-ONLY-W16` sat queued long enough for someone to read its docstring. Had
the card stayed free it would have been training since 03:00, and a `+0.15` would
have entered the record as a finding. The catch was scheduling luck, not process
— which is the argument for making pre-registration routine rather than
fortunate.

*Jointly found: the reading bands were proposed on one side, the derivation from
the read window and the requirement to fix it in the artifact on the other.*


---

## A practice that prevents rather than detects: the degenerate-parameter identity check

Every rule above fires *after* a wrong number exists. Coda 2's pre-registration is
the only prospective one, and it guards the *interpretation* of a result, not its
*computation*. This guards the computation, and it is the cheapest thing in this
document.

**The technique.** Any comparison between a restricted and an unrestricted variant
has a parameter setting where the restriction becomes **vacuous**. At that setting
the two are the *same computation*, so they must agree **to floating point** — not
"closely", not "within noise", exactly. Run it, assert `< 1e-9`, and a silent
indexing, ordering or scoping bug becomes a visible failure.

It needs **no ground truth and no threshold**, which is what makes it different
from everything else here.

**How it was found.** S0.5 compared local (per-block) against global (per-image)
band gating. Two versions produced confident, plausible, wrong answers:

| version | bug | returned |
|---|---|---|
| v1 | wrote ground truth into the local arm's fit region, then scored it | **+3.5 dB** |
| v2 | filled predictions block-by-block but scored via a boolean mask, which indexes row-major across the whole image | **−11.5 dB** |
| v3 | — | **+0.005 dB** |

v1 was caught only because +3.5 dB was implausibly large. **v2 would not have been
caught that way** — a large negative is exactly what "local overfits its small fit
strip" predicts, and it had a ready explanation. The check that caught it: run
with the block size large enough that the scored region is a **single block**, at
which point local and global fit identical pixels with an identical model.

```
B=4   global 25.223  local 25.223   diff +0.0000
B=8   global 25.530  local 25.530   diff +0.0000
B=16  global 25.765  local 25.765   diff +0.0000
```

**Retro-validation.** S0.4f/g *closed a route* without such a check, so it was
applied afterwards. All four hold:

| check | result |
|---|---|
| masks tile the plane exactly once, B ∈ {1,4,8,24}, both geometries | min 1, max 1 — **OK** |
| at B=1 radial and oriented are the same mask | identical — **OK** |
| bands sum back to the original | ≤ 8.9e-16 — **OK** |
| adaptive fit with target = input recovers α = 1 | ≤ 3.1e-13 — **OK** |

So that closure rests on sound machinery. **It was checked because two bugs in one
afternoon showed that "the number looks reasonable" is not evidence** — and both
of those bugs produced numbers that looked reasonable to whoever wrote them.

**Settings available in this project's own work, mostly unused:**

- `B = 1` — oriented and radial gating become identical
- one shared `alpha` for every image — the adaptive arm becomes the static arm
- block size ≥ image — local gating becomes global gating
- `alpha = 1` on a complete band set — reconstruction becomes the identity
- zero-initialised fusion — a residual block becomes a pass-through

> **The rule.** Before trusting a comparison between two variants, find the
> setting where they must coincide and check that they do — to floating point.
> If no such setting exists, the two variants may not be as related as the
> comparison assumes, and that is worth knowing too.

---

## Practical rules

1. **State the conditions with the number, every time.** "0.035 dB" is not a
   fact; "0.035 dB, combined mean, seeds 0/1, iterations 51k–66k" is. This
   applies equally to comparisons you omit — say *why* one is absent (see the
   coda), or a reader will supply a worse reason than the true one.
2. **Never compare across eval regimes.** Confirm both sides read the same paths
   before computing any delta.
3. **Verify through the consumer, not the filesystem.** Call the loader. `ls`
   counts names; `find -type f` does not follow symlinks.
4. **Diff generated artifacts against their control.** Exit code 0 says nothing
   about content.
5. **Three checkpoints minimum before any directional claim.** Two of tonight's
   errors would have survived two points.
6. **Echo the host in every verifier.**
7. **Report measurements and mechanisms separately**, so a wrong mechanism does
   not discredit a good measurement. Tag each `[measured]` or `[interpretation]`.
8. **Watch the monitor's own footprint.** It is part of the system it observes.
9. **Check claims against the printed values, not against your model of them.**
   Twice tonight the refuting value was on screen when the wrong claim was made.
10. **Pre-register the reading bands before the run, derived from the window
    the result will be read in, and write them into the config.** This is the
    only rule here that catches a failure *prospectively*; every other rule
    fires after a wrong reading exists (see Coda 2).
11. **State provenance on anything received from a collaborator** — measured
    or offered — and never upgrade someone else's hedge. Your own hypothesis
    returning to you is not independent confirmation (instance 14).
12. **Remove a disqualified statistic from the report format — do not annotate
    it.** Having established that sign-consistency across checkpoints of one run
    pair is uninformative, it stayed in the most scannable position of every
    subsequent report, with both parties relying on remembering it was
    disqualified. One of them noticed their eye going to it first every time.
    An annotated statistic still occupies the position; a removed one has to be
    asked for deliberately, which is a different act. **Vigilance is not a
    control** — this is Coda 2's lesson applied to reporting format instead of
    to thresholds.
13. **A monitor should degrade by losing one observation, not by losing the
    ability to observe.** Two long-lived connections died silently and took
    their whole watch with them; a short-connection design survived a mid-run
    failure, and the failure appeared *in its own output* (`[9] ssh failed,
    retrying`) rather than as an absence. Both sessions failed this way and
    arrived at the same fix independently — the only design conclusion here
    reached twice, separately. It generalises past connections: prefer many
    cheap independent observations to one expensive continuous one, and make
    a lost observation visible rather than silent.
14. **Distinguish a bound from a null.** Establishing that an effect EXISTS needs
    it to exceed seed noise; establishing that one is ABSENT needs the noise band
    to be tight. With one seed per arm, an observed 0.005 dB supports *"under
    ~0.35 dB"*, never *"nothing"*.

---

*Compiled jointly by two Claude Code sessions working the same repository. Every
instance is from this project's own logs and is reproducible from them.*

---

## A preventive screen: is this difference measurable before you compute it?

Four failures tonight share one arithmetic. Subtracting two estimates that each
carry relative error `r`, where the true difference is a fraction `f` of their
magnitude:

> **`rel_err(difference) ≈ r · √2 / f`**

*Derivation:* two estimates of magnitude `M` with `SD = rM` each; independent, so
`SD(A−B) = rM√2`; the true difference is `fM`; the ratio is `r√2/f`.

| case | r | f | rel. error | |
|---|---:|---:|---:|---|
| floor decomposition | 1.51 | 0.48 | **445%** | not measurable |
| S3.4 criterion | 0.76 | 0.06 | **1791%** | not measurable |
| single-draw floor as a threshold | 0.76 | 1.00 | **107%** | not measurable |
| peak-vs-neighbour selection | 0.76 | 0.02 | **5374%** | not measurable |
| **dilution result** | 0.76 | **10.0** | **11%** | **measurable** |

Both inputs are known **in advance**: `r` from the estimator's construction
(`0.756` for a single `|d|` draw, `≈1.51` for a variance built from one, by the
delta method), and `f` from the effect size you hope to see. **So this runs before
the experiment, which is where the other four would have been caught.**

The last row is what makes it a criterion rather than a story about failures: the
same formula, applied to the one result that *worked*, returns 11%.

### It is a screen, not a calculator

Checked against the only case with an independent empirical answer — the Monte
Carlo on the floor decomposition:

| | relative error |
|---|---:|
| Monte Carlo (95% interval 7–344%, centred 52%) | **~165%** |
| formula | **445%** |

**A factor of 2.7 apart.** Two reasons, and neither rescues the difference:
the formula assumes independence where the two variance estimates partly share a
component, and the Monte Carlo's interval is heavily right-skewed so a
symmetric SE understates it.

So the formula must not be quoted as a predicted error bar. **What it does
reliably is answer the only question that matters: is this above or below 100%?**
Both methods put the decomposition far above and the dilution result far below.

> **The rule.** Before computing a difference of two estimates, evaluate
> `r·√2/f`. Above ~100%, the difference is not measurable and the subtraction
> should not be done — not "done with a caveat", not done. Below, proceed and
> measure the actual interval properly.
