# OboroLabs

![OboroLabs logo](assets/oborolabs.png)

[Русская версия](README.ru.md)

OboroLabs tests music retrieval, image generation and language model inference. It measures whether an audio encoder or a CLAP/MERT ranker picks the labeled match for a musical feature. It also compares ComfyUI profiles on fixed prompts and seeds, and reports prefill, decode and wall time for matched language model workloads.

## What's new in [v1.1.0](https://github.com/OboroAI/OboroLabs/releases/tag/v1.1.0)

| Task | What changed |
| --- | --- |
| [Oboro Aria 1.1](examples/aria-sbs/README.md) | Compare Full and Lite from a local results file with `aria-report`. The example also shows the change from Aria 1.0. |
| [SBS Music Benchmark](docs/en/music.md#sbs-music-benchmark) | Run `sbs-score` on saved predictions. Check table hashes and reproduce both audio scores, caption retrieval and tag retrieval offline. |
| [Earlier releases](CHANGELOG.md) | See MuQ, CLAP, MERT and language model benchmarks from v1.0.0. |

## Quick start

Install the client from the project directory with Python 3.11 or newer on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
oborolabs --help
```

For an offline language model report, run `oborolabs llm-report examples/runtime-measurements.json` from the checkout. For image generation, set up [ComfyUI and a checkpoint](docs/en/running.md#install-comfyui) and run the [smoke benchmark](docs/en/running.md#run-a-smoke-benchmark).

## Oboro Aria 1.1

On [SBS Music Benchmark](examples/aria-sbs/README.md), specialist accuracy averaged **74.89%** across 12 attributes for both editions. Full retrieved a correct result in the first five for **55 of 345** English captions, Lite for **53**. Both editions returned a relevant track in the top five for **282 of 1,151** tag queries. The team used this split during development.

```bash
oborolabs aria-report examples/aria-sbs/test-results.json
```

The example runs offline with the base installation. [Score individual predictions](docs/en/music.md#sbs-music-benchmark) to check a fresh run against the benchmark tables.

## Oboro-CLAP-SBS

[Benchmark results](examples/clap-sbs/README.md) cover 2,535 held-out clips. Mean accuracy across 12 criteria rose from **46.10%** for LAION CLAP to **60.91%** for Oboro's general profile and **66.14%** when the caller specified the criterion. Text Hit@5 rose from 7.23% to 14.77% overall, but fell from 5.93% to 1.19% on free-form descriptions.

```bash
oborolabs clap-report examples/clap-sbs/test-results.json
```

This offline report needs only the base installation. [Run the benchmark from audio](docs/en/music.md#clap-sbs) with `clap-test` and local models.

## Test music retrieval

For free-form descriptions, [compare MuQ with a text adapter](docs/en/music.md#muq-caption-retrieval) using `oborolabs muq-test test.npz --adapter best.npz`. This offline test uses the music extra and cached embeddings from Model Improvement Lab.

Install the NumPy extra and set `SBS` to the directory containing the SBS-Music-Training files. Run an encoder baseline, then test a distance head trained on the same bank in Model Improvement Lab.

```bash
python -m pip install '.[music]'
export SBS=/path/to/SBS-Music-Training
oborolabs music-test "$SBS" --profile mert --axis genre
oborolabs music-test "$SBS" --profile mert --axis genre --weights genre.json
```

Each test triplet names an anchor, a preferred clip and a distractor. The report counts wins, losses and ties on the held-out split. For `overall`, two orientations of a listener judgment count as one decision. On the SBS core genre split, unadapted last-layer MERT picked the labeled clip in 205 of 706 comparisons. These counts describe the supplied candidates for that feature.

`mert`, `mert-mixed`, `clap` and `music-clap` use the core bank. `muq --axis melody` uses the Meertens field recordings. `hybrid` combines CLAP and MERT ranks on the same candidate list and compares a supplied RRF head with equal weights. `custom` accepts a bank from your own encoder. The music command runs offline on saved vectors or ranks.

[Training and runnable example](https://github.com/biscet/ImprovementLab/blob/main/docs/music-retrieval.en.md) · [Music input format and metrics](docs/en/music.md)

## Language model timings

[Historical ThunderLLM measurements](examples/thunderllm/README.md) cover Stages 1–4 and nine research series. The offline analysis includes paired changes, incomplete runs and output differences.

With a ThunderLLM Stage 3 sample array or a Model Improvement Lab `benchmark-export` file:

```bash
oborolabs llm-report samples.json
oborolabs llm-export samples.json > portable.json
```

Both commands work offline. The export keeps qualified token counts, elapsed times,
ordinal case numbers and available quality flags. The report groups cold and warm
replays separately and splits long-context runs by input length. Decode throughput
uses timed generation steps, prefill throughput uses newly processed prompt tokens,
and wall throughput uses all generated tokens. Paired wall-time change compares
summed durations for matching cases and repetitions with equal input and generated
token counts. The report counts unequal workloads, missing partners and excluded
observations. A fully excluded input produces an empty report with reason counts.

The bundled real example includes 48 three-turn replay requests and 6 filled-context
requests. The source experiment used one GPU or a two-GPU layer split with the same
weights. Each placement contributed one qualified observation at each long input
length (32,768, 65,536 and 98,304 tokens). One additional measurement lacked runtime
qualification. Running the following command reproduces 54 accepted measurements,
one exclusion and 27 single-versus-split pairs across the cold, warm and long groups.

```bash
oborolabs llm-report examples/runtime-measurements.json
```

## Documentation

- [Configure and run a benchmark](docs/en/running.md)
- [Resume runs, read reports, and import evaluator scores](docs/en/results.md)
- [Score images with Tesseract, T2I-CompBench++, and HPS v2.0](docs/en/evaluators.md)
- [Code layout and tests](docs/en/development.md)
