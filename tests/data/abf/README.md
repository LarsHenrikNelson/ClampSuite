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

Both files are multi-sweep recordings sampled at 10 kHz; the tests exercise
the first two sweeps of each file. They are committed unmodified from the
source recordings (2026-04-08, cell1).

## SHA256 checksums

```
CEDB2D9E57B70EFD78AE270B7DA6D4FE66EEF6DA9EDEE885F6CD236989F2F8CD  2026_04_08_0002.abf
A232876CE894BD5C8572D4374C8C8A39ECE496254DA229F43B10991E15E2B264  2026_04_08_0003.abf
```
