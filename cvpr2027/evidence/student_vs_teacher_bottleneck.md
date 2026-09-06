# Which bottleneck are three teachers actually aimed at?

Written 2026-09-07, while evaluating the proposal to distil each degradation type from its
own single-task AdaIR specialist instead of from the one all-in-one teacher.

## The identity that bounds the teacher side

An MSE-optimal all-in-one teacher cannot output a specialist's answer. It outputs the
posterior mixture of them:

    T*(x) = E[y | x] = SUM_d P(d | x) E[y | x, d] = SUM_d P(d | x) T*_d(x)

so the expected disagreement between the all-in-one target and the specialist target is
exactly the posterior variance of the specialist outputs:

    E_{x,d} || T*(x) - T*_d(x) ||^2  =  E_x [ Var_{d ~ P(.|x)} T*_d(x) ]

**That variance is the ceiling on what multi-teacher KD can buy on the target side.** Its
limit matters: if the degradation type is obvious from the image -- and rain streaks, haze
and Gaussian noise look nothing alike -- then P(d|x) is near-deterministic, the variance
collapses to ~0, and T* = T*_d. Multi-teacher KD then buys nothing beyond whatever the
specialists gained from a different training protocol.

Two caveats, stated because the identity does not cover them. Real teachers are not
MSE-optimal and not well-specified, so the observed all-in-one/specialist difference also
contains (a) **capacity allocation** -- the all-in-one spends 28.78M parameters over three
tasks while a specialist spends them on one -- and (b) **protocol confound**, already
documented in reports/checkpoint_audit.md: the specialists were trained with different
epoch counts, step counts and dataset sizes, so part of their advantage is exposure.

## The measurement that reframes the question

The identity bounds the TEACHER side. It says nothing about the student, which remains ONE
shared network serving three tasks however many teachers supervise it. Those are different
bottlenecks with different fixes, so put both on one scale.

Matched comparison -- same architecture, same width 16, same `kd_weight: 1.0`, same 90,000
iterations, both scored on leak-free `rain100L`:

| model | tasks it serves | derain (clean) |
|---|---|---:|
| B0V3-KD-FEAT | denoise + derain + dehaze | 35.159 |
| DERAIN-ONLY-KD | derain only | **37.126** |
| | **cost of task-sharing to the student** | **1.967 dB** |

Care needed reading this: B0V3-KD-FEAT's own history reports derain 36.241, but that run
validated on the leaked `test/derain/demo` root, worth about +1.08 dB. The 35.159 above is
its clean re-score. Comparing the two history values directly would understate the effect
by half.

## The comparison

| bottleneck | size on derain | what addresses it |
|---|---:|---|
| student serves three tasks with shared capacity | **1.967 dB** | task-conditional capacity, sampling, single-tasking |
| all-in-one teacher is weaker than a specialist | **0.24-0.31 dB** (upper bound, confounded) | three specialist teachers |

**Student-side interference is roughly 6x the teacher-side specialist advantage.** Three
specialist teachers, even if they transferred perfectly and even if their measured advantage
were entirely specialisation rather than exposure, address at most ~16% of what task-sharing
costs the student on derain.

A second, independent sign that the teacher's target is not the derain bottleneck: a
*single-task 7.45M* student reaches 37.126 on derain, while our *16.63M multi-task* student
reaches 36.143. The smaller model wins by ~1 dB when it does not have to share. That is not
a target-quality limit; it is an allocation limit.

And on dehaze the student already exceeds its teacher (112% of the gap closed, ending
+0.352 above it at seed 0), so on that task it is not teacher-limited at all -- a stronger
dehaze teacher has nothing obvious to give.

## What this does NOT say

It does not say specialist teachers are useless. The identity's ceiling is measurable, and
that measurement is being taken separately (`reports/teacher_disagreement.json`); if the
all-in-one and specialist outputs turn out to disagree strongly, the posterior-variance term
is large and the premise survives. It says only that on derain -- our one substantial
remaining gap at -2.498 dB -- the larger term by a factor of ~6 is on the student side, and
three teachers do not touch it.
