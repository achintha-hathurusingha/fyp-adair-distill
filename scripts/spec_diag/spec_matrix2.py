"""spec_matrix2.py -- addendum: the width-matched (w16) multi-task generalist,
so the w16 dehaze specialist is compared against a generalist of its own size.
Appends into the same /tmp/spec_matrix_results.json."""
import sys
sys.argv = [sys.argv[0]]
exec(open("/tmp/spec_matrix.py").read().replace(
    'MODELS = [', 'MODELS_UNUSED = [').replace(
    'for label, kind, spec, weights in MODELS:',
    '''MODELS = [
    ("GEN S11-W16-DEEP w16 90k", "ckpt", g("runs/s11_w16_deep/*/*/last.pth"), "ema"),
    ("GEN B0V3 w16 s0 90k",      "ckpt", g("runs/b0v3_s0_clean/*/*/last.pth"), "ema"),
]
for label, kind, spec, weights in MODELS:'''))
