## Deployable tile fix: 256 tile + channel means from a 256x256 thumbnail of the whole photo

| model | group | n | full image | 256 tile | tile + full-res means | tile + thumbnail means | share of tile loss recovered by thumbnail |
|---|---|---:|---:|---:|---:|---:|---:|
| S11 | val424 | 424 | 31.328 (+5.5) | 30.723 (+7.3) | 31.090 (+6.1) | 30.125 (+6.9) | -99% |
| S11 | copy76 | 76 | 35.711 (-0.4) | 36.708 (+0.1) | 36.017 (-0.2) | 35.200 (+0.1) | 151% |
| S48 | val424 | 424 | 30.697 (+6.4) | 30.207 (+7.9) | 30.490 (+6.9) | 29.737 (+7.4) | -96% |
| S48 | copy76 | 76 | 35.657 (+0.1) | 36.448 (+0.5) | 35.857 (+0.3) | 35.255 (+0.3) | 151% |

## AdaIR teacher (full image)

- SOTS val424 (n=100): 29.965 dB, dark +6.86/255; input x0.8: 27.673 dB vs 0.8*target, dark +9.74 (equivariant would be +5.49), output-mean ratio 0.765
- SOTS copy76 (n=76): 36.590 dB, dark +0.82/255; input x0.8: 32.771 dB vs 0.8*target, dark +4.24 (equivariant would be +0.65), output-mean ratio 0.776

| AdaIR | n | t0.6_A1.0 PSNR (dark) |
|---|---:|---:|
| seen | 75 | 34.55 (+1.1) |
| unseen | 100 | 29.56 (+5.0) |
