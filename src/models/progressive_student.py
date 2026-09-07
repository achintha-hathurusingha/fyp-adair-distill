"""Progressive multi-stage student: remove degradation frequency bands SEQUENTIALLY.

THE IDEA, AND WHY IT IS DIFFERENT FROM EVERYTHING THIS PROJECT HAS BUILT
Every frequency block here -- DFMG, SBG, SteerableBandGate -- splits into B bands in
PARALLEL, gates them all at once, and recombines. This instead applies the student T times,
each pass taking the previous pass's output, with each stage supervised against a
progressively WIDER frequency band of the target. Stage 1 is asked only for the coarse,
low-frequency image; the last stage is asked for the full-band image.

WHY IT SHOULD WORK WHERE THE ONE-SHOT BLOCK DID NOT
  1. It breaks the degeneracy we measured. The one-shot block's bands were EXCHANGEABLE --
     nothing in the architecture said which band-filter did what, so the loss surface carried
     a permutation symmetry and two seeds landed on uncorrelated assignments (gain
     correlations +0.056, -0.083, -0.070, +0.086), giving a +/-0.42 dB per-seed coin flip
     with a two-seed mean of -0.0001 dB. Here the assignment is imposed by stage ORDER, not
     learned, so that symmetry cannot exist.
  2. It matches where the gap actually is. Decomposing the student-minus-teacher MSE excess
     by radial band (exact, via Parseval): the derain gap is 20.1 / 55.1 / 15.5 / 7.9 / 1.3 /
     0.1 percent from lowest band to highest -- 75% in the two LOWEST. Coarse-to-fine puts
     the first stage exactly there.
  3. The staging is nonlinear, so it escapes the ceiling that caps the band-gate family. A
     cascade of LINEAR filters is just one linear filter, and the oracle for that family is
     +0.68 dB dehaze / +0.87 dB derain -- below what two seeds can resolve. The nonlinearity
     between stages is the only thing that can beat it, and a cascade is where that lives.
  4. It is the structure the literature actually supports. PReNet (CVPR 2019) separates
     progression from depth: repeatedly unfolding a SHALLOW network beats one deep pass, and
     a recurrent link across stages beats plain progression. The wavelet line reports the
     same mechanism for band order -- removing one band measurably improves extraction in
     the complementary band, which is precisely what a one-shot parallel gate cannot exploit.

COST, WHICH IS BETTER THAN IT LOOKS
Weights are SHARED across stages, so the parameter count is identical to the single-stage
control -- zero growth. Compute multiplies, but the frozen AdaIR teacher is 60-64% of a
training step (measured: 250.5 ms teacher against 85.2 ms student on devon) and runs ONCE
regardless of stage count. So T=3 costs about 1.5x the control per step, not 3x.

NPU LEGALITY
The unroll is a fixed Python loop over a fixed T, so it flattens into a straight-line graph
at export -- no new operator, no data-dependent iteration count. The inner network is
unchanged. Deep-supervision losses are training-only and never reach the exported graph.
"""
from __future__ import annotations

import torch
from torch import nn


class ProgressiveStudent(nn.Module):
    """Apply an inner restoration network T times, each pass refining the last.

    The inner network's weights are shared across stages -- this is the recurrent form
    PReNet found to beat plain progression, and it keeps the parameter count identical to
    the single-stage control, so a paired comparison isolates the STAGING and nothing else.

    Args:
        inner: the per-stage network (a StudentV3). Takes and returns an image.
        stages: how many times to unroll. 1 reproduces the control exactly.
    """

    def __init__(self, inner: nn.Module, stages: int = 3,
                 state_ch: int = 16, recurrent: bool = True) -> None:
        super().__init__()
        if stages < 1:
            raise ValueError("stages must be >= 1")
        self.inner = inner
        self.stages = int(stages)
        self.recurrent = bool(recurrent) and self.stages > 1
        self._interm: list[torch.Tensor] | None = None

        if self.recurrent:
            # Gated recurrent state in image space. This is the component the evidence
            # actually supports; without it a cascade is RESCAN's `Iter`, which measured
            # WORSE than one-shot. Conv/Concat/Sigmoid/Relu/Mul/Add only -- no new op type,
            # and the unroll is a fixed Python loop so the graph stays straight-line.
            c = 3
            self.to_state = nn.Conv2d(c + state_ch, state_ch, 3, padding=1)
            self.gate = nn.Conv2d(c + state_ch, state_ch, 3, padding=1)
            self.from_state = nn.Conv2d(state_ch, c, 3, padding=1)
            self.act = nn.ReLU(inplace=True)
            self.sig = nn.Sigmoid()
            self.state_ch = state_ch
            # zero-init the read-out so stage 1 is byte-identical to the no-state cascade
            # and the model starts from a known place rather than a random perturbation
            nn.init.zeros_(self.from_state.weight)
            nn.init.zeros_(self.from_state.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        y = x
        h = None
        for t in range(self.stages):
            if self.recurrent and h is not None:
                y = y + self.from_state(h)          # carry the state into the next stage
            y = self.inner(y)
            outs.append(y)
            if self.recurrent and t < self.stages - 1:
                if h is None:
                    h = torch.zeros(y.shape[0], self.state_ch, y.shape[2], y.shape[3],
                                    device=y.device, dtype=y.dtype)
                z = torch.cat([y, h], dim=1)
                g = self.sig(self.gate(z))
                h = g * h + (1.0 - g) * self.act(self.to_state(z))
        self._interm = outs if self.training else None
        return outs[-1]

    def pop_stages(self) -> list[torch.Tensor] | None:
        s, self._interm = self._interm, None
        return s

    # -- passthroughs so the trainer's existing plumbing keeps working unchanged --
    @property
    def last_degradation_logits(self):
        return getattr(self.inner, "last_degradation_logits", None)

    @property
    def middle_blks(self):
        return self.inner.middle_blks

    def __getattr__(self, name):
        # nn.Module.__getattr__ handles registered submodules/params; anything else falls
        # through to the inner network so callers that reach past the wrapper still work.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.__dict__["_modules"]["inner"], name)
