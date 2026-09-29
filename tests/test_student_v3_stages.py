"""mdta_stages must reject names that would silently do nothing."""
import pytest

from src.models.student_v3 import StudentV3

W24 = dict(width=24, enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12, dec_blk_nums=[2, 2, 2, 2],
           use_dcp_prior=True, use_strip_pool=True, use_oriented_streak=True,
           norm_type="layernorm2d", full_res_norm_type="affine_clamp", clamp_bound=8.0,
           enc_clamp_stages=[3], deep_clamp_bound=32.0)


@pytest.mark.parametrize("bad", [["dec_1"], ["dec4"], ["latent"], ["enc1", "Mid"]])
def test_unknown_stage_names_are_rejected(bad):
    with pytest.raises(ValueError, match="unknown stage"):
        StudentV3(**W24, mdta_stages=bad)


def test_comma_string_form_is_validated_too():
    with pytest.raises(ValueError, match="unknown stage"):
        StudentV3(**W24, mdta_stages="dec1, decoder1")


def test_default_builds_no_mdta():
    m = StudentV3(**W24)
    assert m.mdta_block_count == 0


def test_s42_dec1_builds_exactly_two_mdta_blocks_under_decoder_1():
    m = StudentV3(**W24, mdta_stages=["dec1"])
    assert m.mdta_block_count == W24["dec_blk_nums"][1] == 2
    mdta = [n for n, mod in m.named_modules() if getattr(mod, "_attn_transforms", False)]
    assert mdta and all(n.startswith("decoders.1.") for n in mdta), mdta


def test_s30_max_stage_list_still_builds():
    m = StudentV3(**{**W24, "width": 32}, mdta_stages=["enc0", "enc1", "dec1", "dec2", "dec3"])
    assert m.mdta_block_count == 2 + 2 + 2 + 2 + 2


def test_zero_block_stage_is_rejected():
    with pytest.raises(ValueError, match="no blocks"):
        StudentV3(**{**W24, "dec_blk_nums": [2, 0, 2, 2]}, mdta_stages=["dec1"])
