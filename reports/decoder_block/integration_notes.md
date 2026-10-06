# S48 integration and warm start

1. Copy `reports/decoder_block/block.py` verbatim to `src/models/phase_locked_decoder.py` in the director’s writable checkout. Import `PhaseLockedDecoderBlock` in `src/models/student_v3.py`.

2. Add `phase_locked_decoder: bool = False` to `StudentV3.__init__` and pass `cfg.get("phase_locked_decoder", False)` through `build_student_v3`. Leave the default false so every existing configuration keeps its current module tree and function. Require two decoder blocks at indices 2 and 3 when the flag is true.

3. Build S48’s decoder exactly as now (`student_v3.py:346-364`). **After all pre-existing modules are constructed**, wrap the two fine-stage pairs:

```python
if phase_locked_decoder:
    for index, channels, hidden in ((2, 48, 160), (3, 24, 64)):
        pair = self.decoders[index]
        if len(pair) != 2:
            raise ValueError("PLDB requires exactly two NAFBlocks at D2 and D1")
        self.decoders[index] = PhaseLockedDecoderBlock(
            channels, hidden, first=pair[0], second=pair[1]
        )
```

Put this after the existing optional modules near `student_v3.py:538-541`, before the MDTA count check. The old modules are reused, not reconstructed, so their random initialization and their tensors are unchanged. The forward loop at `student_v3.py:596-619` remains `x = dec(x)`. Keep both strip gates and both oriented streak gates in this arm. Do not enable other optional decoder changes for the controlled S48 comparison.

4. Extract the **EMA model state used by the S48 evaluator** using the repository’s existing checkpoint loader. Build the PLDB model from the otherwise identical S48 config. Remap only these four old prefixes:

```text
decoders.2.0. → decoders.2.first.
decoders.2.1. → decoders.2.second.
decoders.3.0. → decoders.3.first.
decoders.3.1. → decoders.3.second.
```

All other S48 keys retain their names. Load the remapped state with `strict=False`; assert that there are **no unexpected keys** and that **every missing key** belongs only to the new `decoders.2` or `decoders.3` modules named `expand`, `horizontal`, `vertical`, `mix`, or `project`. Do not silently accept a missing old NAFBlock, streak gate, upsampler, or head key. The new `project` weights and bias must remain zero after loading.

5. In evaluation mode on the same fixed input, assert bitwise equality between the S48 model and the remapped PLDB model **before training**. The exact result follows from `project=0` and the reuse of both original blocks. Then run `pytest reports/decoder_block/test_block.py`, export the **whole model** through the repository’s existing operator gate, and measure INT8 Galaxy S24 latency. The standalone ONNX test checks only PLDB’s added path; S48’s inherited NAFBlock normalization remains an existing whole-model export issue (`student_v3.py:99-109`).

6. At matched training steps, use the current S48 KD recipe and evaluator. Record validation and phone-latency results as small JSON files under `reports/decoder_block/`, following `RULES.md`. Run the inference oracle in `DESIGN.md` before committing to training; it can reject the restricted-correction premise at low cost.

