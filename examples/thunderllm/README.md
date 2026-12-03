# ThunderLLM measurements

[Русская версия](README.ru.md) · [Study notes](https://github.com/biscet/ML-Docs/blob/main/docs/runtime/thunderllm.md) · [Placement, bandwidth and Stage 2–3 analysis tools](../../tools/thunderllm/README.md)

These 77 tables preserve selected observations from the original Qwen3.8-27B-UD-Q6_K experiments on V100 and RTX 3060. They describe the historical builds. For example, DFlash2 reduced median request time by about 29% in the short paired study, but only four of eight pairs had identical outputs. In the first mixed-quant trial at 16,384 input tokens, median decode fell from 21.03 to 14.81 tokens/s. Later kernel timings measure a different outcome.

## Reproduce the comparisons

From this directory, use Python 3.11 or later. The script verifies the [catalog](catalog.json) and all CSV digests before reporting. It needs no model, GPU or network.

```sh
python3 report.py
python3 report.py priorities-dflash-pairs on_wall_s --reference off_wall_s --group placement --group identical_output
python3 report.py volta2-requests decode_tps --group input_tokens --group runtime
python3 report.py cache-startup http_health_s --group mode
python3 report.py cache-profiles wall_s --where status=failed
python3 report.py vision-route
```

Specify a table to see its rows. Add a metric for the median and range. With `--reference`, each value is the percentage change against the reference **on the same row**. Negative means a decrease. Repeat `--group` or `--where` to distinguish workloads, phases and profiles. Status, completion, qualification and excluded priming flags are grouped automatically when present. Empty cells indicate missing or inapplicable observations. The script counts them separately.

## Coverage

The study keys identify the original series. Table names start with their study key except for the base studies in `main`.

| Study | What the rows represent |
| --- | --- |
| `main` | `initial` bandwidth, controlled and real tasks. `stage2` requests, agent sessions, turns and one interrupted session. `stage3` unqualified smoke checks and `stage3-r2` replay and long inputs. `split-ab` and `dflash2-ab` long pairs and CUDA phase summaries. `priorities` cache, slots, graphs, speculation and the partially completed rebuild comparison. |
| `placement` | Screening, paired requests, slot reload and browser checks. A = V100 without draft, B = V100 draft, C = RTX draft, D = layer split without draft, M = MTP. The greedy check compares each output to a0 and gives the first differing position, starting at one. |
| `coding` | Five native requests from two browser attempts, including two unfinished requests. Relay time excludes some browser work. |
| `speed` | 131K and shorter replays, restored continuations, graded coding, concurrent slots and failed profiles. Priming rows are excluded from decode comparisons. |
| `vision` | One- and two-slot routes, a cancelled continuation, image checks and the fixture's chat size. |
| `cache` | Startup with mmap or direct I/O, coding profiles, a GPU memory failure, a cancelled trial, browser route and slot image sizes. |
| `reuse1` | Stage 4 blocked by an occupied GPU. Zero new requests. Reference tables reanalyze Stage 3 R2. |
| `reuse2` | Four fresh server blocks, 24 requests and two complete cache interactions. The long-input arms were deferred. |
| `volta1` | Kernel screens, server blocks, long Q8 KV and the decision to reject the candidate despite lower isolated kernel latency. |
| `volta2` | Initial mixed-quant requests, layer samples, later schedule comparisons and visible browser latency. |

## Reading the tables

In the base and reuse placement comparisons A is V100 alone and B is the 3:1 layer split. In the priorities DFlash comparison the draft stays on V100. `prompt_n` counts newly processed tokens, `cache_n` counts reused tokens and `predicted_n` is the native decode counter. Its convention can differ from the number of emitted tokens. Rates use tokens/s, energy uses joules, and time uses seconds or milliseconds as labeled.

The 2,485 rows include individual observations, paired comparisons and statistics derived from the same runs. Do not pool them as independent samples. Match context, placement, draft, workload and output length before comparing rates. Stage 2 task success and runtime evidence are separate fields. The first Stage 3 attempt is unqualified, and R2 has one long-input row without sufficient evidence. Only the V100 rebuild has accepted pairs. Kernel sums and replay timings cannot establish model quality or performance on a new build.

The export selects numeric counters, generic labels and outcome flags from historical CSV and JSON records. It omits prompts, outputs, raw logs, device identifiers, paths and original snapshots. Digests identify the exported files. They do not verify the original machines or reproduce the GPU experiments.
