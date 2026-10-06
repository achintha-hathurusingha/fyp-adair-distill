"""Phase-Locked Decoder path (reports/decoder_block/DESIGN.md): default off, identity at init, exact S48 warm start."""
import copy

import torch

from src.models.phase_locked_decoder import PhaseLockedPath
from src.models.student_v3 import StudentV3

CFG = dict(width=24, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=2, dec_blk_nums=[2, 2, 2, 2])


def test_default_off_builds_nothing():
    assert StudentV3(**CFG).pldb is None


def test_path_identity_and_cell_detail_invariant():
    torch.manual_seed(0)
    p = PhaseLockedPath(24, 64)
    y = torch.randn(1, 24, 32, 48)
    assert torch.equal(p(y), y)                      # zero-initialised projection
    torch.nn.init.normal_(p.project.weight)
    out = p(y)
    def detail(t):                                   # (I - U2 A2) t
        return t - torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(t, 2), scale_factor=2, mode="nearest")
    assert torch.allclose(detail(out), detail(y), atol=1e-5)


def test_s48_weights_warm_start_exactly():
    torch.manual_seed(0)
    base = StudentV3(**CFG).eval()
    pl = StudentV3(**CFG, pldb_stages=[2, 3], pldb_hidden={2: 160, 3: 64}).eval()
    missing, unexpected = pl.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("pldb.") for k in missing)
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        assert torch.equal(base(x), pl(x))
    assert sum(p.numel() for p in pl.parameters()) - sum(p.numel() for p in base.parameters()) == 50888
