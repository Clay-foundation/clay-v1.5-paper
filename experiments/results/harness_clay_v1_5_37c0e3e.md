# Clay v1.5 in the SatML harness (the maintainers' run)

`harness_clay_v1_5_37c0e3e.csv` is `results/models/tt_clay_v1_5_large.csv` from `torchgeo/geo-eval-harness`, copied
unchanged. The harness maintainers ran Clay v1.5; we did not.

| Field | Value |
|---|---|
| Repository | https://github.com/torchgeo/geo-eval-harness (MIT) |
| Commit | `37c0e3edab37dd27b139c6e05fc15c6dbc2ff0ce` (merge of pull request 996, 2026-12-01), later than the leaderboard snapshot `83ca5cb` |
| SHA-256 | `3fe581012b5d324ae67893242d8b63033dacc7566c554ad6905bbe97ac1223f8` |
| Copied here | 2026-12-01 |

Used by: Table 2, Clay's three segmentation cells (`sen1floods11-s2`, `sen1floods11-s1`, `burn_scars`). Each is the
mean test mIoU over the three `seg-upernet` rows with `adaptation = frozen` (`experiments/table2/from_leaderboard.py`,
`CLAY_SEG`). The file also holds LoRA rows and other datasets, which the table does not use.
