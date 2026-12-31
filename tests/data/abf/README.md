# ABF test recordings

Real `.abf` recordings used by `tests/loader/neo_loader_test.py` to exercise
`ABFLoader`, including the pulse-segment API built from the Clampex epoch
table. Committing them keeps those tests runnable offline, on any machine,
and in CI. The GIN repository (`SCANIMAGE_DATA_URL` in
`tests/data_downloads.py`) remains reserved for the much larger
one-file-per-acquisition ScanImage corpora.

| File | Protocol | Contents |
|------|----------|----------|
| `2026_04_08_0002.abf` | step | baseline 500 ms, step pulse 1000 ms; pulse level increments +25 per sweep (-150 -> -125 -> ...) |
| `2026_04_08_0003.abf` | ramp | baseline 50 ms, ramp 1000 ms; baseline (+100/sweep) and ramp (+120/sweep) levels increment per sweep |
| `2026_04_10_0010.abf` | step | baseline 500 ms, step pulse 1000 ms; pulse level increments +25 per sweep (-150 -> -125 -> ...); same protocol as `2026_04_08_0002.abf` but from a cell firing burst trains at high amplitudes (the BUG-37 spike-window regression fixture) |
| `2026_12_31_0001.abf` | stimulus file (`.atf`) | model cell, one 8 s sweep at 10 kHz with voltage and current (`Isec_2`). The `.atf` has 64 000 samples: +50 pA in the first and last 2000, -50 pA in 30 000-35 000. Shows that Clampex holds the first and last 1/64 of the sweep, does not shift the stimulus, and keeps its last value after the end of the file (C17 in `PLAN.md`) |

The files from April are multi-sweep recordings sampled at 10 kHz; the tests exercise
the first two sweeps of each file. All files are committed unmodified from the
source recordings (2026-04-08, cell1). `2026_04_10_0010.abf` is committed
unmodified from the source recording (2026-04-10, cell3).
`2026_12_31_0001.abf` is not used by a test yet.

## SHA256 checksums

```
CEDB2D9E57B70EFD78AE270B7DA6D4FE66EEF6DA9EDEE885F6CD236989F2F8CD  2026_04_08_0002.abf
A232876CE894BD5C8572D4374C8C8A39ECE496254DA229F43B10991E15E2B264  2026_04_08_0003.abf
FFA5634C15154B5B4E041824DAA7DEB4DF1604270CA5437AABCDDF09196A75D2  2026_04_10_0010.abf
F136679438500E1757FC3D99A65800A7C0564ABD9E7DA80149123789437D23EC  2026_12_31_0001.abf
```
