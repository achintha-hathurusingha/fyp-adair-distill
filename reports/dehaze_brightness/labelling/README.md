# Clean-image haze labelling kit

This kit has 517 images: all 417 SOTS ground-truth scenes and 100 OTS training clear images. The OTS images were sampled with seed 0, ten from each haze-score decile. Codes and image order were shuffled together. The images reveal neither source nor score. Keep `key.csv` and `ots_decile_edges.json` away from raters until both have finished.

## For each rater

1. Copy the `label.html` file and the whole `img/` folder together. Open `label.html` in Chrome or Firefox. It works offline from `file://`.
2. Enter your name or initials. Judge the *clean* image shown. Press **H**, **C**, or **U**, or click a button. Use **Left/Right** arrows or the buttons to move. You can go back and change an answer. The note box is optional.
3. **HAZY** means a visible haze or smog veil: distant buildings or ridges washed out toward grey or white, low contrast in the middle and far field, or a milky horizon. **CLEAR** means distant objects are crisp with normal contrast; a plain overcast or blue sky alone is **not** haze. **UNSURE** means only the far horizon is slightly soft, or you cannot decide in about 3 seconds.
4. Label independently. Do not discuss images or labels until both raters are done. Do not zoom. Spend about 2–3 seconds per image, about 20–25 minutes total.
5. Press **Download CSV**. If it warns that images are unlabelled, return to those images before sending your file. Send back only your `labels_<rater>.csv` file. Each rater must use a different name.

Answers are saved in the browser when storage is available. If browser storage is blocked, labelling and CSV download still work, but closing the page loses unfinished work. Download a CSV before closing.

## Merge after both CSVs arrive

From the repository root, run:

```bash
taskset -c 0-7,12-31 nice /home/minura/miniforge3/envs/adair-distill/bin/python scripts/dehaze_brightness/merge_labels.py --key reports/dehaze_brightness/labelling/key.csv path/to/labels_rater1.csv path/to/labels_rater2.csv
```

You may supply more than two CSVs. Results appear in `reports/dehaze_brightness/labelling/lists/`. The SOTS files list scene IDs: `sots_cleangt_list.txt` means every rater chose clear, `sots_hazygt_list.txt` means every rater chose hazy, and `sots_disputed_list.txt` contains all other cases, including unsure and blanks. The script reports pairwise Cohen's kappa, confusion matrices, and haze-score AUC for unanimous clear versus hazy items. The OTS summary reports unanimous hazy rates by score decile and a suggested threshold; disputed items are excluded from rate and fit denominators. The threshold uses the full-population decile boundaries in `ots_decile_edges.json`.

The merge script rejects duplicate, unknown, or missing codes and repeated rater names. Incomplete rows with blank labels are allowed and remain disputed.
