Read RULES.md (bundle) and obey it. Use live web search.
TASK B1: literature for an advanced DECODER block to replace plain NAFBlock x2 at some decoder stages of our phone-NPU restoration student S48
(3-task all-in-one denoise/derain/dehaze, NAFNet-style U-Net width 24, decoder [2,2,2,2]; final 90k: 30.95 / 37.13 / 30.29 vs AdaIR teacher 31.25 / 38.64 / 30.07;
derain is the biggest gap). Our own survey of 74 NAFNet-based papers (today) is in the bundle (PAPERS.md, TESTED.md): use it, then search beyond it:
2023-2026 decoder / reconstruction / upsampling-fusion blocks for image restoration, all-in-one restoration, and mobile/efficient restoration that report
phone or NPU latency (CVPR/ICCV/ECCV/NeurIPS/ICLR/AAAI/TIP/TPAMI, NTIRE/MAI efficient tracks). Also skip-fusion designs (how decoder merges encoder skips),
large-kernel / dilated depthwise mixers, reparameterisable blocks, gated convs, channel-mixing without softmax, multi-scale decoders, progressive/residual
refinement heads.
HARD NPU CONSTRAINTS for any candidate we would adopt: allowed ops Conv (any kernel, depthwise, dilated, strided), Avg/Max/GlobalAvg pool, Add, Sub, Mul,
Sigmoid, ReLU/HardSwish/Clip, Concat, static Split/Slice, PixelShuffle/DepthToSpace, static Resize. Avoid FFT, softmax pixel attention (runs but measured
471-564 ms for PromptIR/Restormer on our phone), deformable conv, gather/top-k, dynamic shapes, extra LayerNorm. Latency budget: whole model within +15 % of 4.84 ms.
EARLIER MEASURED FAILURES (do not re-propose without a concrete reason it would differ): decoder frequency-mining gate (DFMG), PAFB pyramid low-pass,
task-gated channel routing, MDTA attention at one decoder stage, pyramid global context, Haar-shrink block, sigmoid-bounded gated block, field+layer heads.
KEPT: oriented streak gate at the 2 finest decoder stages, strip pooling after the coarsest decoder stage.
OUTPUT one file LIT.md: a table of 12-20 candidate mechanisms: name, paper (venue, year, URL), what it does in one line, evidence (dataset, gain over its
baseline, table number), cost (params/FLOPs/latency if reported), NPU-legal? (yes/no/with change), relevance to derain/dehaze; then a short ranked shortlist
of the 5 most promising for OUR decoder with reasons. Output only the file block.
