"""Non-invasive module capture plus checked reconstruction of FFT intermediates."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import io
import json
import zstandard as zstd

import numpy as np
import torch

from src.models.adair_freq_fix import _hard_mask_upstream, _soft_mask
from .common import write_json


def load_tensor(path):
    """Read a losslessly byte-shuffled tensor archive (or legacy NPY/Zstd)."""
    with open(path, "rb") as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
        data = stream.read()
    if data.startswith(b"\x93NUMPY"):
        return np.load(io.BytesIO(data), allow_pickle=False)
    header, payload = data.split(b"\n", 1)
    meta = json.loads(header)
    dtype = np.dtype(meta["dtype"])
    unshuffled = np.frombuffer(payload, np.uint8).reshape(dtype.itemsize, -1).T.copy()
    return unshuffled.reshape(-1).view(dtype).reshape(meta["shape"])


def tensors(value, prefix="output"):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from tensors(v, f"{prefix}.{i}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from tensors(v, f"{prefix}.{k}")


def stats(value):
    x = value.detach()
    v = x.abs() if x.is_complex() else x
    v = v.float()
    return dict(shape=list(x.shape), dtype=str(x.dtype),
                min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                std=float(v.std(unbiased=False)), rms=float(v.square().mean().sqrt()),
                zero_fraction=float((v == 0).float().mean()), finite=bool(torch.isfinite(x).all()),
                complex_statistics="magnitude" if x.is_complex() else None)


class Capture:
    def __init__(self, model, directory: Path, *, full=True):
        self.model, self.directory, self.full = model, directory, full
        self.records, self.maps, self.frequency = [], {}, {}
        self.handles, self.methods, self.projected, self.rates = [], {}, {}, {}
        self.stored = {}

    def save(self, name, output, kind="module"):
        values = {key: x.detach().cpu() for key, x in tensors(output)}
        record = dict(index=len(self.records), name=name, kind=kind,
                      outputs={key: stats(x) for key, x in values.items()})
        if self.full:
            record["files"] = {}
            for key, x in values.items():
                array = x.numpy()
                digest = hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode()
                                        + array.tobytes()).hexdigest()
                file = f"tensor_{digest}.tensor.zst"
                if digest not in self.stored:
                    with open(self.directory / file, "wb") as raw:
                        with zstd.ZstdCompressor(level=1).stream_writer(raw) as stream:
                            stream.write(json.dumps(dict(dtype=array.dtype.str, shape=array.shape)).encode()+b"\n")
                            stream.write(array.reshape(-1).view(np.uint8).reshape(-1, array.dtype.itemsize).T.tobytes())
                    self.stored[digest] = file
                record["files"][key] = file
        self.records.append(record)
        if "." not in name or name.endswith(("fft_low", "fft_high", "mask")):
            for key, x in values.items():
                if x.ndim == 4:
                    self.maps[name + ":" + key] = x.abs().float().mean((0, 1)).numpy()

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        from net.model import FreModule
        for name, module in self.model.named_modules():
            def hook(m, inputs, output, name=name):
                self.save(name or "model", output)
                if name.endswith(".conv1") and name.split(".")[0].startswith("fre"):
                    self.projected[name.split(".")[0]] = output.detach()
                if name.endswith(".rate_conv"):
                    self.rates[name.split(".")[0]] = output.detach().sigmoid()
            if self.full or "." not in name or name.startswith("fre"):
                self.handles.append(module.register_forward_hook(hook))
            if isinstance(module, FreModule):
                old = module.fft
                self.methods[module] = ("fft" in module.__dict__, old)
                def wrapped(x, n=128, name=name, module=module, old=old):
                    high, low = old(x, n)
                    projected, rate = self.projected[name], self.rates[name]
                    if getattr(module, "_freqfix_mode", None) == "soft" and "_freqfix_last" in module.__dict__:
                        mask = _soft_mask(projected.shape[-2:], rate[:, :1], rate[:, 1:],
                                          module._freqfix_tau, projected.device, projected.dtype)
                    else:
                        mask = _hard_mask_upstream(projected.shape[-2:], rate[:, :1], rate[:, 1:], n)
                    spectrum = module.shift(torch.fft.fft2(projected, norm="forward"))
                    low_complex = torch.fft.ifft2(module.unshift(spectrum * mask), norm="forward")
                    high_complex = torch.fft.ifft2(module.unshift(spectrum * (1 - mask)), norm="forward")
                    low_error = float((low_complex.abs() - low).abs().max())
                    high_error = float((high_complex.abs() - high).abs().max())
                    if max(low_error, high_error) > 1e-5:
                        raise AssertionError(f"FFT reconstruction disagrees in {name}")
                    for key, value in dict(projected=projected, rates=rate, mask=mask,
                                           spectrum=spectrum, low_complex=low_complex,
                                           high_complex=high_complex, fft_low=low, fft_high=high).items():
                        self.save(name + "." + key, value, "frequency_internal")
                    self.frequency[name] = dict(alpha=float(rate[0, 0]), beta=float(rate[0, 1]),
                        coverage=float(mask.mean()), low_rms=float(low.square().mean().sqrt()),
                        high_rms=float(high.square().mean().sqrt()),
                        low_reconstruction_error=low_error, high_reconstruction_error=high_error,
                        split_recombination_error=float((low_complex + high_complex - projected).abs().max()),
                        para1_rms=float(module.para1.square().mean().sqrt()),
                        para2_rms=float(module.para2.square().mean().sqrt()),
                        hw=list(projected.shape[-2:]))
                    return high, low
                module.fft = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        for module, (was_bound, old) in self.methods.items():
            if was_bound:
                module.fft = old
            else:
                del module.fft
        write_json(self.directory / "index.json", self.records)
        write_json(self.directory / "frequency.json", self.frequency)
        np.savez_compressed(self.directory / "maps.npz", **self.maps)
        called = {r["name"] for r in self.records if r["kind"] == "module"}
        write_json(self.directory / "not_executed.json",
                   [name for name, _ in self.model.named_modules() if name and name not in called])


@contextmanager
def disable_branch(model):
    """Ablate frequency-derived contribution while retaining learned para2."""
    original = {}
    try:
        for name in ("fre1", "fre2", "fre3"):
            module = getattr(model, name)
            original[name] = module.para1.detach().clone()
            with torch.no_grad():
                module.para1.zero_()
        yield
    finally:
        with torch.no_grad():
            for name, value in original.items():
                getattr(model, name).para1.copy_(value)
