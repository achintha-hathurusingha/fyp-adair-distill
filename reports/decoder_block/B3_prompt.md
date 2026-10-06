Read RULES.md and B2_prompt.md (bundle). Your first design, MOCE (DESIGN_v1_MOCE_rejected.md in the bundle), is REJECTED by the director. Reasons:
1. NOT WHAT WAS ASKED. The user wants an advanced BLOCK that REPLACES the plain NAFBlock pairs inside decoder stages (at least D2 and D1; D3 optional), i.e. a new
   decoder block design, not an RGB output head that keeps the NAFBlocks.
2. Its global-offset head repeats a measured failure: FOLD-NAF's global token went unused (0.07 dB). Cause (FOLD_FAILURE.md in the bundle): training uses 128-px
   crops, which cannot estimate the image-wide airlight/brightness (crop correlation 0.17 vs 0.45 on full images); the teacher itself has a -0.029 brightness
   bias. Any global-statistics path trained on 128-px crops hits the same wall: either solve that explicitly or leave global colour out of the block.
3. It ignored the strongest diagnosis signal: D2/D1 are capacity-starved (75k params, 0.45 % of the model) because width at full resolution costs MACs, while
   they carry the largest ablation losses and the streak-ghost error (74 % of derain error on streak pixels, mostly MID/LOW frequency).
DESIGN TARGET NOW: an original decoder block for D2 and D1 (replacing NAFBlock x2 at each, optionally D3) that buys substantially more representational capacity
at those resolutions at roughly the SAME MACs as the NAFBlock pair it replaces (+0.35 GMAC ceiling for the whole decoder change; you may reclaim the two
strip-pooling gates, which measure ~0 dB), and that is specifically suited to removing broad, oriented, mid/low-frequency streak residue without hurting the
55 %-high-frequency denoise case. Keep the oriented streak gates unless your block subsumes them (then say so and account for their -2 to -3 dB derain role).
Same NPU op whitelist, zero-init identity, warm-start from S48 (explain how S48's NAFBlock weights map into the new block so training starts from S48's function),
same novelty process (3 candidates -> closest prior work via live search -> keep only what is new -> pick one with a quantitative justification).
Same deliverables (DESIGN.md, block.py, test_block.py, integration_notes.md). Output only the file blocks.
