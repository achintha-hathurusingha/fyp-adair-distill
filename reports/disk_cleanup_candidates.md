# devon disk: cleanup candidates (2026-10-05, nothing deleted yet)

Disk: 1.8 TB, 97–98 % used (42–53 GB free). The whole `/home/minura` account is ~520 GB; the other ~1.2 TB belongs to
other users on devon. Himeth's AdaIR run crashed twice on full-disk checkpoint writes (3 Oct ~01:30, 5 Oct 03:37).
devon has NO NFS (no nfs-common, Proxmox port 2049 not reachable); "move" targets = Proxmox (root@10.8.158.19, TBs free)
or aberdeen (1.6 TB free) via rsync over the 100 Mb/s link (~2–3 h per 100 GB).

## A. Ours, safe to delete (regenerable or duplicate)
| item | size | why safe |
|---|---:|---|
| `best.pth` in finished runs (keep S48, S47, S11 seeds 0/1/2) | ~13 GB of 14.3 | every metric is in history.json; last.pth (final weights + EMA) kept |
| conda package cache `~/miniforge3/pkgs` (`conda clean --all`) | 4.7 GB | download cache only |
| `fyp-adair-distill-wt/runs/smoke_queue` | 2.0 GB | smoke tests of the old queue worktree |
| `runs/adair_v79/**/*.onnx` (16 files; keep profile.json) | ~1.9 GB | ONNX exports, regenerable; latencies already recorded |
| `runs/determinism` | 1.2 GB | old determinism check; conclusion in reports |
| `fyp-adair-distill-ddp/runs` | 1.0 GB | DDP smoke runs |
| `~/.npm` cache | 0.6 GB | cache |
| **subtotal** | **~24 GB** | |

## B. Ours, shrink in place
| item | saving | trade-off |
|---|---:|---|
| strip `optimizer` + rng state from `last.pth` of finished runs (keep model + EMA) | ~7–8 GB | those runs can no longer be resumed (all are finished/abandoned) |

## C. Ours, move to Proxmox/aberdeen (cold archives)
| item | size | note |
|---|---:|---|
| `~/teacher-experiments` (AdaIR test01–test18) | 39 GB | cited by reports; keep a manifest; test18 alone 14 GB |
| `third_party/*/weights` (released checkpoints) | ~5 GB of 6.2 | re-downloadable; needed only for audits |
| keep: `data/Train` 15 GB, `weights_stable` 2.5 GB, S48/S47/S11 runs | | needed for training / the video |

## D. Not ours: ask the owner (do not touch)
| item | size | owner |
|---|---:|---|
| `Minura/Distilled-AdaIR/cache` | 58 GB | Minura (looks like a regenerable cache) |
| `Nuwan/SAM/data` | 122 GB | Nuwan (video datasets) |
| `Himeth/AdaIR/runs` (epoch_00..17.pt, 115 MB each + last.pt 347 MB) | 22 GB | Himeth (per-epoch checkpoints; keep last few) |
| `Himeth/.pipcache` | 3.9 GB | Himeth |
| conda envs `agrivision` 8.0, `sam2long` 8.8, `cricket3d` 6.2, `pmrf-aio` 6.5 GB | 29.5 GB | check who still uses them |
