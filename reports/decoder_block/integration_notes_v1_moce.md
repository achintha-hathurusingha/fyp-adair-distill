# MOCE integration into `src/models/student_v3.py`

These are director-side edits. Keep S48’s NAFBlock pairs, streak gates, and existing module order. Add the new module **last** in `__init__`, after the existing `global_dec_sca` construction (`student_v3.py:538-541`), so construction of every shared S48 module consumes the same RNG sequence.

1. Add `mean_orthogonal_escrow: bool = False` beside `global_dec_sca` in `StudentV3.__init__` (`student_v3.py:209`). Keep it default-off in `build_student_v3`: add `mean_orthogonal_escrow=cfg.get("mean_orthogonal_escrow", False)` to its `kwargs`, beside its other architecture flags. Expose the same key in the arm config only.

2. After the `global_dec_sca` construction, add:

   ```python
   self.mean_orthogonal_escrow = None
   if mean_orthogonal_escrow:
       from reports.decoder_block.block import MeanOrthogonalCorrectionEscrow
       self.mean_orthogonal_escrow = MeanOrthogonalCorrectionEscrow(
           d2_channels=decoder_channels[-2],
           d1_channels=decoder_channels[-1],
           hidden_channels=24,
       )
   ```

   For the default four-stage S48 geometry these channel counts are 48 and 24. The director may copy `block.py` into an importable `src/models/` module instead and change only this import; keep the block implementation identical.

3. In `forward`, immediately before the decoder loop (`student_v3.py:596`), set `d2_for_escrow = None` and `d1_for_escrow = None`. At the **end** of each loop iteration, after `dec_cond[i]` (`student_v3.py:618-619`), capture:

   ```python
   if self.mean_orthogonal_escrow is not None:
       if i == len(self.decoders) - 2:
           d2_for_escrow = x
       elif i == len(self.decoders) - 1:
           d1_for_escrow = x
   ```

4. Replace the final three forward lines (`student_v3.py:621-623`) with:

   ```python
   x = self.ending(x)
   x = x + inp
   if self.mean_orthogonal_escrow is not None:
       x = self.mean_orthogonal_escrow(
           d2_for_escrow, d1_for_escrow, x
       )
   return x[:, :, :h, :w]
   ```

   The zero-mean guarantee applies to the padded RGB tensor. The final crop can slightly change the mean for dimensions that require padding.

## Warm start and checks

Load the **same S48 EMA weights used by the evaluator**, selecting the repository’s actual EMA state-dict key after inspecting that checkpoint. Construct the flagged model with the same S48 architecture settings, then call `load_state_dict(ema_state, strict=False)`. Assert that every missing key begins with `mean_orthogonal_escrow.` and that there are **no** unexpected keys. Do not silently accept other mismatches. Start a fresh optimizer and step counter under the existing KD recipe; loading an S48 optimizer state would not initialise the new parameter group.

Before training, feed the same tensor through S48 and the warm-started flagged model in eval mode and require `torch.equal` outputs. Run `pytest -q reports/decoder_block/test_block.py`; it writes `reports/decoder_block/test_results.json`, including the ONNX histogram and measured convolution MACs. Then export the **whole** flagged model and measure Galaxy S24 INT8 latency, batch 1, against the 4.84 ms S48 baseline. The arm is within the specified latency budget only if measured latency is at most `4.84 × 1.15 = 5.566 ms`; MACs alone are insufficient.
