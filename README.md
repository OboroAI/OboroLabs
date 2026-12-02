# OboroLabs

![OboroLabs logo](assets/oborolabs.png)

[Русская версия](README.ru.md)

OboroLabs compares image generation profiles in ComfyUI and reports language model timings from ThunderLLM or Model Improvement Lab. Image runs share prompts, seeds and dimensions. Language model reports pair matching workloads and measure prefill, decode and wall time.

## Quick start

Install the client from the project directory with Python 3.11 or newer on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
oborolabs --help
```

For an offline language model report, run `oborolabs llm-report examples/runtime-measurements.json` from the checkout. For image generation, set up [ComfyUI and a checkpoint](docs/en/running.md#install-comfyui) and run the [smoke benchmark](docs/en/running.md#run-a-smoke-benchmark).

## Language model timings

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

## What's next

OboroLabs will grow into a broader model benchmarking library. We plan to add more model workloads, execution backends, and evaluation methods over time.
