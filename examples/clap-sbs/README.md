# Oboro-CLAP-SBS retrieval benchmark

[Русская версия](README.ru.md) · [Measurements](test-results.json)

[Oboro-CLAP-SBS](https://huggingface.co/oboro-ai/Oboro-CLAP-SBS/tree/cef66b92182463924537329010e2ebef607dd933) raised mean audio accuracy from **46.10% to 60.91%** with its general profile. Choosing a profile by musical criterion raised it to **66.14%**. Text Hit@5 rose overall, but free-form descriptions dropped from 30 hits to 6.

## Reproduce the report

Run this from the OboroLabs repository root after installing the CLI.

```bash
oborolabs clap-report examples/clap-sbs/test-results.json
```

The command checks the saved measurements and recalculates the comparison offline. It needs no model, audio or GPU. To rerun inference with local models and recordings, use [`oborolabs clap-test`](../../docs/en/music.md#clap-sbs).

The [original evaluation](https://github.com/biscet/ImprovementLab/blob/7e2d9fe364a5beed8827d4c89b5b05f227bba36b/scripts/clap_evaluation.py) compared [LAION CLAP HTSAT unfused](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a) and the merged Oboro model on 2,535 held-out [SBS clips](https://huggingface.co/datasets/oboro-ai/SBS-Music-Training/tree/faa55a18bb9a6e6ec786325f43500bb2758563cc). Validation determined all checkpoints before testing. Both models used one centered window per clip, up to 10 seconds at 48 kHz mono, with CLAP repeat padding for short clips.

## Independent CPU replay

OboroLabs recomputed the [CPU measurements](test-results.cpu.json) from the original recordings and frozen Transformers weights. The replay used Python 3.12.3, PyTorch 2.8.0, Transformers 4.57.6, NumPy 2.2.6, SciPy 1.15.3 and SoundFile 0.13.1 with `--device cpu --batch-size 16`. It read no cached features or predictions from Improvement Lab.

The CPU run matched the original GPU run in correct counts for all 12 criteria, both specialists and every text group. Some raw fractions differ in the last decimal places because the original runner averaged float32 values and the replay divided integer counts. To check model identity and equality of the count-based reports, run this from the checkout.

```bash
python -m unittest tests.test_clap_report.ClapReportTests.test_cpu_replay_matches_original
```

## Audio similarity

A comparison succeeds when the preferred clip has strictly higher cosine similarity to the reference. Ties count as misses. Each criterion contributes equally to the mean. The **By criterion** column uses the matching specialist for `drum_timbre` and `instrument` and `general` for the other ten criteria. The caller must know the criterion before encoding both the reference and the candidates.

Cells show correct choices and accuracy. Changes compare the chosen profile with LAION in percentage points before rounding.

| Criterion | Trials | LAION | General | By criterion | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `drum_rhythm` | 264 | 100 (37.88%) | 128 (48.48%) | 128 (48.48%) | +10.61 |
| `drum_timbre` | 264 | 164 (62.12%) | 136 (51.52%) | **259 (98.11%)** | +35.98 |
| `genre` | 706 | 386 (54.67%) | 492 (69.69%) | 492 (69.69%) | +15.01 |
| `instrument` | 699 | 472 (67.53%) | 448 (64.09%) | **561 (80.26%)** | +12.73 |
| `kick_pattern` | 54 | 4 (7.41%) | 5 (9.26%) | 5 (9.26%) | +1.85 |
| `kick_timbre` | 128 | 4 (3.12%) | 118 (92.19%) | 118 (92.19%) | +89.06 |
| `melody` | 513 | 94 (18.32%) | 267 (52.05%) | 267 (52.05%) | +33.72 |
| `mood_arousal` | 77 | 50 (64.94%) | 50 (64.94%) | 50 (64.94%) | 0.00 |
| `mood_valence` | 48 | 28 (58.33%) | 25 (52.08%) | 25 (52.08%) | -6.25 |
| `overall` | 22 | 18 (81.82%) | 20 (90.91%) | 20 (90.91%) | +9.09 |
| `perceived_tempo` | 381 | 170 (44.62%) | 267 (70.08%) | 267 (70.08%) | +25.46 |
| `vocals` | 465 | 244 (52.47%) | 305 (65.59%) | 305 (65.59%) | +13.12 |
| **Mean across 12 criteria** | 3,621 | **46.10%** | **60.91%** | **66.14%** | **+20.03** |

Both specialists reversed the losses seen with the general profile. Mood valence still fell from 28 to 25 correct. Kick patterns remained difficult at 5/54. Only 22 comparisons support the `overall` score.

The separate `music-test` bank benchmark gives half credit for distance ties and groups `overall` rows by listener judgment. This test counts each triplet independently.

## Text search

The 2,430 audio–text pairs yielded 1,659 distinct queries and 2,225 searchable clips. Hit@5 counts a query once if any paired clip appears in the first five results. Every group uses the full gallery. Changes compare `general` with LAION in percentage points.

| Queries | Count | LAION hits (Hit@5) | General hits (Hit@5) | Change (pp) |
| --- | ---: | ---: | ---: | ---: |
| All queries | 1,659 | 120 (7.23%) | 245 (14.77%) | +7.53 |
| New wording | 1,421 | 89 (6.26%) | 181 (12.74%) | +6.47 |
| Repeated wording | 238 | 31 (13.03%) | 64 (26.89%) | +13.87 |
| Free-form descriptions | 506 | 30 (5.93%) | 6 (1.19%) | -4.74 |

Repeated wording also appeared in training or validation with different recordings. All 506 free-form descriptions belong to the new wording group. Adding them again would double-count those queries.
