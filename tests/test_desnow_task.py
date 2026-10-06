"""The desnow task (CSD): pairs by identical basename, trains in the multitask loader and evaluates like derain."""
import numpy as np
from PIL import Image

from src.data.build import TASK_IDS, MultiTaskTrainDataset
from src.data.datasets import build_dataset, resolve_pair_target


def _img(p, v):
    Image.fromarray(np.full((40, 48, 3), v, np.uint8)).save(p)


def _paired(root, n=3):
    (root / "input").mkdir(parents=True); (root / "target").mkdir()
    for i in range(n):
        _img(root / "input" / f"{i}.png", 200); _img(root / "target" / f"{i}.png", 100)
    return root


def test_task_id_is_new_and_old_ids_unchanged():
    assert TASK_IDS["desnow"] == 3
    assert (TASK_IDS["denoise"], TASK_IDS["derain"], TASK_IDS["dehaze"]) == (0, 1, 2)


def test_pairs_by_basename(tmp_path):
    r = _paired(tmp_path / "csd")
    assert resolve_pair_target(r / "input" / "1.png", r / "target", "desnow").name == "1.png"


def test_eval_dataset(tmp_path):
    ds = build_dataset("desnow", _paired(tmp_path / "csd"), sigma=25, seed_mode="filename")
    name, deg, clean = next(iter(ds))
    assert len(ds) == 3 and deg.shape == clean.shape and float(deg.mean()) > float(clean.mean())


def test_multitask_dataset_tags_desnow(tmp_path):
    ds = MultiTaskTrainDataset({"desnow": _paired(tmp_path / "csd")}, patch_size=32)
    _, _, meta = ds[0]
    assert meta["task"] == 3 and meta["sigma"] == -1.0
