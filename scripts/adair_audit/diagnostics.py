"""Gradient, resolution and spectral correctness diagnostics."""
from __future__ import annotations

import copy

import torch

from src.models.adair_freq_fix import _soft_mask, _hard_mask_upstream
from .common import ARMS, OUT, crop, datasets, load_model, write_json
from .trace import Capture


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    results = dict(resolution=[], gradients=[], signals=[], boundaries=[])
    image = next(iter(datasets()["dehaze"]))[1].unsqueeze(0).cuda()
    for arm in ARMS:
        model = load_model(arm)
        for size in (128, 256, 512):
            # Resize used only for controlled resolution diagnosis, not metrics.
            x = torch.nn.functional.interpolate(image, (size, size), mode="bilinear", align_corners=False)
            with torch.no_grad(), Capture(model, OUT / "resolution" / arm / str(size), full=False) as cap:
                model(x)
            results["resolution"].append(dict(arm=arm, size=size, frequency=cap.frequency))
        m = copy.deepcopy(model.fre3).requires_grad_(True)
        m.zero_grad(set_to_none=True)
        high, low = m.fft(torch.rand(1, 3, 64, 64, device="cuda"))
        (low.square().mean() + .37 * high.square().mean()).backward()
        results["gradients"].append(dict(arm=arm, parameters={n:
            dict(connected=p.grad is not None, norm=None if p.grad is None else float(p.grad.norm()))
            for n, p in m.named_parameters() if n.startswith(("rate_conv", "conv1"))}))
        del model, m
        torch.cuda.empty_cache()
    for size in (64, 127, 128, 255, 256, 257, 512):
        for rate in (.49, .5, .51):
            a = torch.tensor([[[[rate]]]])
            mask = _hard_mask_upstream((size, size), a, a)
            results["boundaries"].append(dict(size=size, rate=rate, coverage=float(mask.mean()),
                                              half_width=int((size // 128 * a).int())))
    n = 64
    grid = torch.arange(n).float()
    signals = dict(constant=torch.ones(n, n), impulse=torch.zeros(n, n),
                   low_sine=torch.cos(2 * torch.pi * 2 * grid/n).repeat(n, 1),
                   high_sine=torch.cos(2 * torch.pi * 24 * grid/n).repeat(n, 1))
    signals["impulse"][n//2, n//2] = 1
    a = torch.tensor([[[[.25]]]])
    mask = _soft_mask((n, n), a, a, .05, a.device, a.dtype)
    for name, signal in signals.items():
        x = signal[None, None]
        spectrum = torch.fft.fftshift(torch.fft.fft2(x, norm="forward"), dim=(-2, -1))
        low = torch.fft.ifft2(torch.fft.ifftshift(spectrum * mask, dim=(-2,-1)), norm="forward")
        high = torch.fft.ifft2(torch.fft.ifftshift(spectrum * (1-mask), dim=(-2,-1)), norm="forward")
        error = float((low+high-x).abs().max())
        assert error < 1e-5
        results["signals"].append(dict(name=name, reconstruction_error=error,
            low_energy=float(low.abs().square().mean()), high_energy=float(high.abs().square().mean())))
    write_json(OUT / "diagnostics.json", results)
    print("diagnostics complete", flush=True)


if __name__ == "__main__":
    main()
