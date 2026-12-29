# Legacy JSON test data

Real files saved by the old ClampSuite GUI (v0.0.5). They are the offline
fixtures for the legacy JSON import (C8i in `PLAN.md`): ClampSuite still reads
these files so that old saved work, especially hand-curated events, can be
opened, but it no longer writes them. Larger sets live on GIN
(`CSJSON_DATA_URL` in `tests/data_downloads.py`): `msn_current_clamp`
(AD0_1–33, the same recordings as the ScanImage `msn_current_clamp` set) and
`msn_epsc` (the first 10 acquisitions, AD0_44–53, of mEPSC experiment
`2024_03_07_2`, plus its YAML and xlsx, which cover AD0_31–60).

## `2024_03_20_8/` — mEPSC, one epoch (trimmed)

Two of the experiment's 30 acquisitions (AD0_343 … AD0_372), plus the
experiment's YAML and results workbook. All four files are committed
unmodified from the owner's analysis folder; only the other 28 JSON files
were left out.

| File | Contents |
|------|----------|
| `2024_03_20_8_AD0_343.json` | `accepted: true` in the JSON, but listed under `Deleted acqs` in the YAML, so it is **rejected**; 19 events in `final_events`, 0 deleted |
| `2024_03_20_8_AD0_344.json` | accepted; 15 kept events (`final_events`, `saved_events_dict`), 5 deleted (count only — positions are not saved) |
| `2024_03_20_8.yaml` | GUI settings and `Deleted acqs: {mini: [343]}` |
| `2024_03_20_8.xlsx` | final results for all 30 acquisitions; the `Raw data` sheet lists every kept event of the accepted acquisitions (197 = 216 kept events across the 30 JSONs − AD0_343's 19) |

Each JSON holds the raw trace (`array`, 103 000 samples at 10 kHz, the last
3 000 an RC check) and the filtered trace (`final_array`, 100 000 samples) as
text, so one acquisition is about 4 MB. `.gitattributes` marks this folder
`-text` so line endings and the checksums below stay exact on every platform.

## SHA256 checksums

```
818117149BE874B0DB08636BC0A6C64607CDB1540D900BF5DC4E5627F4CA8604  2024_03_20_8/2024_03_20_8_AD0_343.json
F78B6FB55F805D2769118ED1E5254616EBC4D48858BE2F256F64FC82D9EFB260  2024_03_20_8/2024_03_20_8_AD0_344.json
9513970FF165AA9E9CB77160A69BF5B50E8B8845FFE79A5D04B717DE25AFE3F9  2024_03_20_8/2024_03_20_8.yaml
F9AA472D64C0ED3FA5009082CC87B6E2FD80AA29947592F8F8E6E6133EF46D79  2024_03_20_8/2024_03_20_8.xlsx
```
