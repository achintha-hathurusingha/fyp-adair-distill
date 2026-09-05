# CVPR 2027 submission record

Everything the paper rests on, in one place. Created 2026-09-06.

**Target:** CVPR 2027, Seattle. Abstract ~7 Nov, paper ~13 Nov 2026 (provisional -- the
official CFP is not published yet; re-check before relying on these).

**Thesis:** an audit of what all-in-one restoration benchmarks actually measure, plus a
deployable corrected baseline.

---

## Start here

| file | what it is |
|---|---|
| **`DECISIONS.md`** | every significant decision, its reasoning, and what would overturn it |
| **`research_plan.md`** | the current plan, the pivot, and the order of work |
| **`checkpoint_inventory.md`** | the third-party checkpoints on disk and what each is usable for |

## The three contributions, and the evidence for each

| | claim | evidence file |
|---|---|---|
| **C** | AdaIR's frequency module never executes, and the published results were obtained with it inert | `evidence/dehaze_dataset_comparison.md` (final section) |
| **D** | ~1 dB of published SOTS-outdoor dehaze is train/test overlap | `evidence/dehaze_dataset_comparison.md`, `evidence/sots_full_vs_clean.json` |
| **B** | Published architectures cannot reach mobile hardware | `evidence/npu_compare_papers.json`, `evidence/npu_compare_latency.json` |
| supporting | a deployable student: 4.835 ms, 206.8 FPS, 1347/1347 layers on NPU | `evidence/npu_bench_s11.json` |

## Honest record

| file | what it is |
|---|---|
| `evidence/negative_results.md` | every hypothesis tested and rejected |
| `evidence/arm_rescores.json`, `evidence/clean_eval_rescore.json` | clean re-scores; the authoritative PSNR numbers |
| `evidence/all_models_vs_teacher.txt` | the master comparison table |
| `evidence/committee_review.md` | an internal critical review |

## Live, NOT copied here

These are written continuously by running jobs and scripts, and must stay where the code
expects them. Read them at `reports/` in the repo root:

- `reports/dashboard/index.html` -- regenerated every 5 min while training runs;
  served at http://localhost:8901/
- `reports/two_paper_plan.md` -- the running lab notebook, appended on every arm completion
- `reports/sots_overlap_audit.json` -- being written by the audit now in progress

**Why they were not moved.** Scripts hardcode `reports/` paths, a dashboard daemon writes
there every five minutes, and an audit job is writing there as this folder is created.
Moving them would have broken running work for a cosmetic gain. The copies here are
snapshots of the finished artifacts; the live files remain canonical for anything still
changing.

## Open actions, in priority order

1. **SOTS overlap audit across other released checkpoints** -- running. Decides whether D
   is field-wide or AdaIR-specific. If it does not generalise, the paper is materially
   weaker and the plan needs revisiting.
2. **Re-audit every dehaze claim against the corrected late-training floor** (0.561, not
   0.203). Analysis only, not yet done.
3. **Multi-seed the load-bearing claims** once the three running arms finish. Currently
   1 of 14 arms has more than one seed -- the single biggest reviewer target.
4. Finish the DCP / strip-pooling ablations (running) -- the first attributable per-operator
   claims in the project.
