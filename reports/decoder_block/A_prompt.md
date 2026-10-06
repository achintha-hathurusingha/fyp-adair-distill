Read RULES.md (in the bundle) first and obey it. You are READ-ONLY: write scripts as text; the director runs them and sends results back.
TASK A1: write ONE diagnosis script `diag_decoder.py` for our student S48 (StudentV3, src/models/student_v3.py, all code in the bundle). FINAL checkpoint:
runs/1p5b/S48-ENCKD/S48-ENCKD_seed0_20260928_195630/last.pth (90k). Load it exactly like remotion/tools/extract_s48.py `load_student` (build_model(ck["config"]),
load ck["model"]); ALSO check trainer.validate (bundle) for whether evaluation uses EMA weights and do the same. Teacher: load_teacher(teacher_checkpoint("all_in_one"))
like extract_s48.py. Data via src/data/datasets.py build_dataset / DenoiseTestDataset / PairedTestDataset and src/eval/evaluate.py exactly as trainer.validate does
(same padding, clamp, PSNR). Sets: data/test/denoise/bsd68 sigma 25 (all 68), data/test/derain/rain100L (all 100), data/test/dehaze/sots_clean (first 100 sorted;
state it). GPU cuda:0 if free memory > 8 GB else CPU; batch 1; torch.no_grad.
Measure (write all to reports/decoder_block/diag_results.json; print a compact summary):
 1. Baseline PSNR per task. Then per-component ablation dPSNR per task, each alone: for each decoder stage i in 0..3 and each NAFBlock j in it, set that block's
    beta and gamma to 0 (block becomes identity); whole stage i (all its blocks identity); skip connection i (replace x+skip by x); dec_strip bypass; streak_gates
    '2' and '3' bypass (return input); middle_blks whole-stage identity and mid_strip bypass for reference. Restore weights after each ablation.
 2. Error anatomy per task on baseline outputs: radial power spectrum of (out-gt) split into low (<1/8 Nyquist), mid, high bands (share of error energy per band);
    error on rain-streak pixels (|input-gt| max over RGB > 8/255, dilated 3x3) vs the rest; for SOTS: error in dense-haze vs light-haze pixels (dark channel of input,
    top vs bottom 30 %).
 3. Teacher-student gap per decoder level: linear CKA (on 2000 random spatial positions per image, features flattened over channels, 30 images per task) between
    each S48 decoder stage output (decoders.i after its gates) and each AdaIR decoder level (hook teacher.net.decoder_level3, decoder_level2, decoder_level1,
    refinement; check names in third_party/AdaIR net/model.py excerpt in the bundle; if names differ, list available modules and pick the 4 decoder levels).
    Also a ridge-regression linear readout per stage: predict the clean image (avg-pooled to that stage's resolution, 3 channels) from the stage features
    (fit on 15 images, test on 15) -> readout PSNR per stage per task, S48 vs teacher at the same resolution.
 4. Effective receptive field: for 20 images per task, gradient of the centre pixel of each decoder stage output (sum over channels) w.r.t. the input; report the
    radius containing 90 % of |grad| mass, S48 vs teacher's matching level.
 5. Cost: params and MACs of each decoder stage (ups+decoders+gates) at 1x3x256x256 (count MACs with forward hooks on Conv2d: kh*kw*cin/groups*cout*Hout*Wout).
Keep runtime under ~45 min on GPU. Output only the file block(s).
