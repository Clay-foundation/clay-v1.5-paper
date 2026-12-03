# Table 2 segmentation rows: where each cell comes from

All runs are in `torchgeo/geo-eval-harness`, `results/models/<model>.csv`, method `seg-upernet`, 30 epochs, batch size 16.
Values are test mIoU in %. Checked on 2026-12-03 at harness commit `37c0e3edab37dd27b139c6e05fc15c6dbc2ff0ce`.

## Clay v1.5 (frozen encoder, mean ± SD of 3 seeds)

File: `tt_clay_v1_5_large.csv`, copied unchanged to `experiments/results/harness_clay_v1_5_37c0e3e.csv`.

| Task | Seeds 0 / 1 / 2 | Printed |
|---|---|---|
| `sen1floods11-s2` | 89.06 / 89.17 / 89.16 | 89.1 ± 0.1 |
| `sen1floods11-s1` | 79.81 / 79.31 / 79.81 | 79.6 ± 0.3 |
| `burn_scars` | 88.34 / 87.74 / 88.39 | 88.2 ± 0.4 |

## Comparator cells (from the pinned leaderboard file, `satml_leaderboard_83ca5cb.json`)

Each printed value equals one run in the model's results file. Five of the six are LoRA or full fine-tuning runs.

| Task | Cell | Model file | Run that equals it | Same model, frozen, mean of 3 seeds |
|---|---|---|---|---|
| `sen1floods11-s2` | 89.02, Best other EO | `olmoearth_v1_2_base.csv` | full fine-tuning, seed 2 | 88.55 |
| `sen1floods11-s2` | 78.65, Best general | `swinv2_large_window12to16_192to256.csv` | frozen, seed 0 | 78.03 |
| `sen1floods11-s1` | 82.25, Best other EO | `olmoearth_v1_2_base.csv` | full fine-tuning, seed 1 | 80.50 |
| `sen1floods11-s1` | 81.70, Best general | `swinv2_large_window12to16_192to256.csv` | LoRA, seed 0 | 80.25 |
| `burn_scars` | 94.00, Best other EO | `tt_prithvi_eo_v2_600.csv` | LoRA, seed 0 | 90.37 |
| `burn_scars` | 89.99, Best general | `vit_large_patch16_dinov3.csv` | LoRA, seed 0 | 82.14 |

The last column is for context only: it is the same model's own frozen runs, not the best frozen model in the row, and
the table does not use it.

## Clay v1 Base

The pinned leaderboard file has the earlier Clay v1 Base at 89.37 on `sen1floods11-s2` (`tt_clay_v1_base`, multispectral).
Table 2 does not offer Clay v1 Base as a comparator (`experiments/table2/from_leaderboard.py`).

## Clay v1.5 classification rows

The 15 classification cells are unchanged by the harness update: at commit `37c0e3e`, the best linear-probe value over
`tt_clay_v1_5_large.csv` and `tt_clay_v1_5_large_cls.csv` equals the printed cell on every row.

## To check a row

```bash
gh api "repos/torchgeo/geo-eval-harness/contents/results/models/tt_prithvi_eo_v2_600.csv?ref=37c0e3edab37dd27b139c6e05fc15c6dbc2ff0ce" -H "Accept: application/vnd.github.raw" | grep "^burn_scars,seg-upernet"
```
