# Code layout and tests

[OboroLabs](../../README.md) · [Русская версия](../ru/development.md)

The base client uses the Python 3.11+ standard library. Install `.[music]` to run the NumPy music benchmarks and their tests. The installed `oborolabs` command and `python3 -m bench` run the same CLI. Existing scripts can still use `python3 -m imagebench` and import `imagebench.*`.

- [SBS scoring](../../bench/sbs.py) checks complete predictions. [Aria reports](../../bench/aria_report.py) validate local summaries. Both use the standard library.
- [CLAP reports](../../bench/clap_report.py) run with the standard library. Install `.[clap]` for [audio preparation](../../bench/clap_inputs.py), [model inference](../../bench/clap_inference.py) and their tests.
- [CLI](../../bench/cli.py) dispatches commands. [Planning](../../bench/plan.py) validates config and enumerates jobs. [Workflow binding](../../bench/workflow.py) fills the API graph.
- [Runner](../../bench/runner.py) coordinates warm-up and resume. The [ComfyUI client](../../bench/comfy.py) measures HTTP requests, and [storage](../../bench/storage.py) owns locking, integrity checks, and writes.
- [Reporting](../../bench/report.py) exports verified records. [Timing](../../bench/timing.py) calculates latency statistics, and [quality](../../bench/quality.py) imports scores and compares matched cases.
- [Evaluators](../../bench/evaluators) run Tesseract and HPS and exchange inputs and scores with CompBench++.
- [Types](../../bench/types) holds shared schemas. [Constants](../../bench/constants) holds limits, defaults, and CSV headers.

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```

The tests cover plan and workflow validation, output integrity and locking, timing, evaluator protocols, and end-to-end CLI behavior. They use fixture PNGs, a local mock ComfyUI HTTP server, and fixture evaluator outputs. See ComfyUI's [API route reference](https://docs.comfy.org/development/comfyui-server/comms_routes) for the server endpoints.
