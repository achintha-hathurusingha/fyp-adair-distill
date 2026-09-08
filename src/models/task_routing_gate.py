"""Task-gated static channel mixing -- soft routing, NPU-legal.

Motivated by reports/channel_routing.md. See that document for the causal
ablation; the short version is that the teacher's MDTA routing is worth 15.153
dB on derain against the best possible diagonal gate, that the useful part of
it is static and task-selected rather than content-dependent, and that it lives
at the half-resolution decoder (derain) and full-resolution encoder (denoise),
not at the bottleneck.

NAFNet's SCA is a diagonal gate: GlobalAveragePool -> 1x1 -> multiply gives a
C-vector, so it can only SCALE channels. This block adds the missing action --
a C x C mix -- while keeping every operator inside the deployment allowlist.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskRoutingGate(nn.Module):
    """y = x + sum_k g_k * (W_k x), with g from global context.

    `n_tasks` static 1x1 mixing matrices, blended by independent sigmoid gates
    computed from the pooled input. Every expert always executes -- this is
    SOFT routing. Hard top-k routing would be value-dependent control flow and
    is forbidden by the export contract.

    Ops emitted: GlobalAveragePool, Conv, Relu, Sigmoid, Split, Mul, Add.
    All are already present in the baseline graph, so the op-type DIFF is zero.
    """

    def __init__(self, channels: int, n_tasks: int = 3, reduction: int = 4):
        super().__init__()
        self.n_tasks = n_tasks
        hidden = max(8, channels // reduction)
        self.squeeze = nn.Conv2d(channels, hidden, 1)
        self.excite = nn.Conv2d(hidden, n_tasks, 1)
        self.experts = nn.ModuleList(
            [nn.Conv2d(channels, channels, 1, bias=False) for _ in range(n_tasks)])
        # Identity at init. Gradient still reaches every expert on step 1,
        # because dL/dW_k is proportional to g_k * x, not to W_k.
        for e in self.experts:
            nn.init.zeros_(e.weight)
        nn.init.zeros_(self.excite.bias)
        self.act = nn.ReLU(inplace=True)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.sig(self.excite(self.act(self.squeeze(
            F.adaptive_avg_pool2d(x, 1)))))
        gs = torch.split(g, 1, dim=1)          # Split, not Slice
        y = x
        for k, expert in enumerate(self.experts):
            y = y + gs[k] * expert(x)
        return y

    def extra_repr(self) -> str:
        return "n_tasks=%d" % self.n_tasks
