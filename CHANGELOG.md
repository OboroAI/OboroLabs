# Changelog

## 1.1.0 · 2026-12-15

- Compare Oboro Aria 1.1 Full and Lite with `aria-report`. Check the 12 attribute counts, the two macro accuracies and the retrieval summaries in a local result bundle.
- Replay a complete SBS Music Benchmark submission with `sbs-score`. The client checks the four frozen table hashes and processes full rankings or compact ranks and top-five lists using the Python standard library.
- Include aggregate Aria results, a comparison with Aria 1.0 and English and Russian instructions. The example contains no audio, model files or per-query predictions.

## 1.0.0 · 2026-12-15

- Compare MuQ-MuLan and a frozen text adapter on the same caption bank. `muq-test` reports Hit@1, Hit@5, Hit@10, mean reciprocal rank and paired rank changes.
- Optionally reorder the top five matches with training tag covariance. The evaluator checks the training bank, adapter and covariance digests and keeps the original scores alongside the reranked scores.
- Evaluate music similarity from cached vectors, learned heads or CLAP/MERT rank fusion with `music-test`. Replay CLAP-SBS from local recordings with `clap-test` or reproduce the bundled aggregate comparison with `clap-report`.
- Export and compare qualified language model timings with `llm-export` and `llm-report`. Include the historical ThunderLLM tables, paired analysis and incomplete runs.
- Use `bench` as the Python package. The `oborolabs` command, `python -m imagebench` and legacy imports remain available. Check the installed version with `oborolabs --version`.

## 0.1.0

- Compare ComfyUI configurations on fixed cases, resume verified runs and report timing and quality scores.
