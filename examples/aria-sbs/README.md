# Oboro Aria on SBS Music Benchmark

[Русская версия](README.ru.md) · [Music guide](../../docs/en/music.md#sbs-music-benchmark)

Compare the two native editions of Aria 1.1 from the repository root with Python 3.11 or newer. This command works offline.

```bash
oborolabs aria-report examples/aria-sbs/test-results.json
```

[The example](test-results.json) preserves the aggregate scores and checkpoint digests from [Aria 1.1](https://huggingface.co/oboro-ai/Oboro-Aria-1.1/blob/main/test-results.json). The [Aria 1.0 figures](https://huggingface.co/oboro-ai/Oboro-Aria-1.0/blob/65acedf46ed042ba55cc161f7c1022d37a9959ca/comparison.json) below are historical reference values. The command compares only the two 1.1 editions.

| Metric | 1.0 Full | 1.1 Full | 1.0 Lite | 1.1 Lite |
| --- | ---: | ---: | ---: | ---: |
| Global macro accuracy | 57.85% | 57.85% | 57.85% | 57.85% |
| Specialist macro accuracy | 71.05% | 74.89% | 71.05% | 74.89% |
| Caption hits @5 out of 345 | 55 | 55 | 53 | 53 |
| Tag hits @5 out of 1,151 | 187 | 282 | 187 | 282 |

Each of the 12 audio attributes contributes equally to macro accuracy. Both 1.1 editions got 2,757 of 3,594 specialist comparisons right, up from 2,728. For English captions, Full had two more hits than Lite in the top five and one fewer in the top ten. The two editions had identical tag hit counts at all three cutoffs.

The [benchmark](https://huggingface.co/datasets/oboro-ai/SBS-Music-Benchmark/tree/08c58369b26fece27d3b93fbb3876086d47db051) uses 2,413 recordings. These examples were used during development. The results describe this split and do not measure Russian search, humming or performance on a new collection. The example excludes audio, model files and individual predictions. Use [`sbs-score`](../../docs/en/music.md#score-saved-predictions) for independent scoring of a local run.
