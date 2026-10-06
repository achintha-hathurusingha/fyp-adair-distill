Read RULES.md (bundle) and obey it. Use live web search. You are READ-ONLY: output files as text.
TASK B2: invent a NEW decoder mechanism for our phone-NPU restoration student S48, driven by the measured diagnosis (DIAGNOSIS.md in the bundle).
The user rejected a shortlist of borrowed blocks (LIT.md) as "no new idea": the deliverable must be an ORIGINAL mechanism, not a re-labelled existing block.
Existing blocks may appear only as components.
EVIDENCE TO DESIGN FROM (DIAGNOSIS.md): D2/D1 (1/2 and full res, 48/24 channels) do most of the work and hold the derain error but have only 75k params because
every channel there costs full-resolution MACs; derain error is ~74 % on streak pixels and mostly MID/LOW frequency (broad streak ghosts), not fine texture;
dehaze error is 97.7 % low-frequency and equal in dense and light haze (a global colour/brightness offset); receptive field is already near-global; both
strip-pooling gates now give ~0 dB (their budget can be reclaimed); at D2 the teacher's features are far more linearly decodable (denoise 29.7 vs 21.1 dB);
denoise must not regress.
ALREADY TAKEN (do not re-propose): S51-GSCA (bottleneck GAP -> per-stage 1x1 -> channel scale on decoder outputs; doc in bundle); everything in LIT.md's
shortlist as a standalone block; measured failures listed in LIT.md / B1_prompt.md.
NPU CONSTRAINTS: allowed ops Conv (any kernel, depthwise, dilated, strided), Avg/Max/GlobalAvg pool, Add, Sub, Mul, Sigmoid, ReLU/HardSwish/Clip, Concat,
static Split/Slice, PixelShuffle/PixelUnshuffle (DepthToSpace/SpaceToDepth), static Resize. No FFT, no softmax pixel attention, no deformable conv, no gather,
no dynamic shapes, no extra LayerNorm. Whole-model latency budget +15 % of 4.84 ms (INT8 Galaxy S24); use MACs at 256x256 as the proxy and keep the decoder
change under +0.35 GMACs total. Zero-init so S48's weights can initialise it exactly (block = identity at init) and the existing KD recipe still applies.
PROCESS: (1) propose 3 genuinely different original mechanisms, each tied to a specific diagnosis number; (2) for each, web-search the closest prior work
(2-3 papers) and state precisely what is new; drop any that turns out not to be new; (3) pick ONE (or one combined design) with the best expected gain per MAC
for derain/dehaze and least denoise risk, and justify it quantitatively.
DELIVERABLES (file blocks, names exactly): DESIGN.md (name; one-paragraph idea; diagram in text; exact math with tensor shapes at D2 and D1; op list; params
and MACs at 256x256 per stage vs the NAFBlock pair it replaces or augments; where it goes and why, citing DIAGNOSIS numbers; novelty table vs closest work with
URLs; expected effect and a pre-registered reading rule vs S48 at matched steps with S11's seed spread as the noise floor; risks and the cheapest falsification
test), block.py (standalone PyTorch, torch only; a class with forward(x) and, if it needs them, extra inputs passed explicitly), test_block.py (pytest: shapes at
widths 48 and 24 and at 192/96 if applicable; exact identity at init; ONNX export opset 17 at 1xCx256x256 with an op histogram asserting only allowed op types;
MAC count), integration_notes.md (exact changes needed in src/models/student_v3.py behind a default-off flag, and how to warm-start from the S48 checkpoint).
Output only the file blocks.
