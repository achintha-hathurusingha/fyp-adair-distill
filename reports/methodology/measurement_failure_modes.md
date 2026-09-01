# When a correct measurement produces a wrong answer

**A methodological finding from one night's work, 2026-08-31 → 09-01.**

Two sessions ran experiments on this project overnight and produced eight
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

---

## What actually caught them

Not review, and not care. In every case a **control** or a **direct check**:

| failure | what caught it |
|---|---|
| eval-regime mismatch (a phantom −3.026 dB) | a regime-matched control |
| single-draw floor (an apparent +0.234) | the *third* matched checkpoint |
| dangling symlinks | calling the loader instead of `ls` |
| undefined correlation | reading the source of the other experiment |
| wrong-machine edit | `git status` on the machine that mattered |
| dropped config keys | diffing the generated artifact against its control |
| log-age liveness | asking what the log actually records |

**The K11 arc is the clearest example.** One measurement, read three times:
**phantom-negative** (−1.335 dB, an eval-regime artifact) → **apparently-positive**
(+0.234 dB, a single-draw floor artifact) → **no consistent effect** (the honest
reading). Two measurement errors in *opposite directions* around a true null. The
first was caught only because a matched control was built; the second only
because a third checkpoint arrived.

---

## Practical rules

1. **State the conditions with the number, every time.** "0.035 dB" is not a
   fact; "0.035 dB, combined mean, seeds 0/1, iterations 51k–66k" is.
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

---

*Compiled jointly by two Claude Code sessions working the same repository. Every
instance is from this project's own logs and is reproducible from them.*
