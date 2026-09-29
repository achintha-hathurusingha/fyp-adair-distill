"""Minimal operator/block probes, explicitly distinct from whole-model tests."""
from __future__ import annotations

import argparse
import traceback

import numpy as np
import torch
from torch import nn

from src.models.adair_freq_fix import _hard_mask_upstream, _soft_mask
from .common import OUT, load_model, write_json


class Mask(nn.Module):
    def __init__(self, soft):
        super().__init__()
        self.soft = soft

    def forward(self, image):
        a, b = image[:, :1].sigmoid(), image[:, 1:].sigmoid()
        if self.soft:
            return _soft_mask((128, 128), a, b, .05, image.device, image.dtype)
        # Preserve the original rank-two dynamic slice indices exactly.
        mask = torch.zeros(1, 1, 128, 128, device=image.device)
        h = (128 // 128 * a[0, 0]).int()
        w = (128 // 128 * b[0, 0]).int()
        mask[0, :, 64-h:64+h, 64-w:64+w] = 1
        return mask


class Resize(nn.Module):
    def forward(self, image):
        return torch.nn.functional.interpolate(image, (32, 32), mode="bilinear")


class Shift(nn.Module):
    def forward(self, image):
        return torch.roll(image, (16, 16), (2, 3))


class ComplexMagnitude(nn.Module):
    """|z| for a complex tensor carried as a trailing real/imaginary pair."""

    def forward(self, image):
        return torch.sqrt(image[..., 0] ** 2 + image[..., 1] ** 2 + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = load_model("released_original", "cpu")
    dest = OUT / "probes"
    dest.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 384, 32, 32)
    blocks = {
        "transformer48": (model.encoder_level1[0], (torch.rand(1, 48, 256, 256),)),
        "transformer384": (model.latent[0], (x,)),
        "cross_attention": (model.fre1.channel_cross_l, (x, torch.rand_like(x))),
        "frequency_modulation": (model.fre1.frequency_refine, (x, torch.rand_like(x))),
        "downsample": (model.down1_2, (torch.rand(1, 48, 256, 256),)),
        "upsample": (model.up4_3, (x,)),
        "bilinear_resize": (Resize(), (torch.rand(1, 3, 256, 256),)),
        "shift": (Shift(), (x,)),
        "soft_mask": (Mask(True), (torch.rand(1, 2, 1, 1),)),
        "original_mask": (Mask(False), (torch.rand(1, 2, 1, 1),)),
        # Appended last on purpose: inserting earlier would shift every seeded input above.
        "layer_norm": (model.latent[0].norm1, (torch.rand(1, 384, 32, 32),)),
        "complex_magnitude": (ComplexMagnitude(), (torch.rand(1, 384, 32, 32, 2),)),
    }
    rows = []
    for name, (block, inputs) in blocks.items():
        names = ["image", "context"][:len(inputs)]
        block.eval()
        row = dict(name=name, shapes=[list(x.shape) for x in inputs], status="started")
        try:
            with torch.no_grad():
                output = block(*inputs).numpy()
            torch.onnx.export(block, inputs, str(dest / f"{name}.onnx"), opset_version=17,
                              input_names=names, output_names=["output"], dynamo=False)
            np.savez_compressed(dest / f"{name}.npz", output=output,
                                **{f"input_{n}": x.numpy() for n, x in zip(names, inputs)})
            import onnxruntime as ort
            actual = ort.InferenceSession(str(dest / f"{name}.onnx"), providers=["CPUExecutionProvider"]).run(
                None, {n: x.numpy() for n, x in zip(names, inputs)})[0]
            row.update(status="exported", onnx_max_error=float(np.max(np.abs(actual-output))))
        except Exception as exc:
            row.update(status="export_failed", error=str(exc))
            (dest / f"{name}.log").write_text(traceback.format_exc())
        rows.append(row)
    # Direct ONNX representation isolates QNN support from PyTorch lowering.
    import onnx
    from onnx import helper, TensorProto
    for inverse in (0, 1):
        name = "onnx_idft" if inverse else "onnx_dft"
        shape = [1, 384, 32, 32, 2]
        graph = helper.make_graph([helper.make_node("DFT", ["image"], ["output"],
            axis=3, inverse=inverse, onesided=0)], name,
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)])
        proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(proto)
        onnx.save(proto, str(dest / f"{name}.onnx"))
        image = torch.rand(*shape)
        complex_input = torch.view_as_complex(image)
        op = torch.fft.ifft if inverse else torch.fft.fft
        reference = torch.view_as_real(op(complex_input, dim=3)).numpy()
        import onnxruntime as ort
        actual = ort.InferenceSession(str(dest / f"{name}.onnx"), providers=["CPUExecutionProvider"]).run(
            None, {"image": image.numpy()})[0]
        np.savez_compressed(dest / f"{name}.npz", input_image=image.numpy(), output=reference)
        rows.append(dict(name=name, shapes=[shape], status="exported",
                         onnx_max_error=float(np.max(np.abs(actual-reference))),
                         diagnostic="one-dimensional DFT constituent; not a replacement AdaIR graph"))
    write_json(dest / "results.json", rows)
    if args.submit:
        from .hub import submit
        for row in rows:
            if row["status"] == "exported":
                submit(row["name"], dest / f"{row['name']}.onnx")


if __name__ == "__main__":
    main()
