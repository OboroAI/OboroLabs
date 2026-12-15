"""Command-line arguments and dispatch for the benchmark."""

import argparse
import json
import sys
from pathlib import Path

from bench.constants.benchmark import COLD, WARM
from bench.constants.comfy import DEFAULT_TIMEOUT_S
from bench.evaluators.compbench import export_compbench, import_compbench
from bench.evaluators.hps import evaluate_hps
from bench.evaluators.ocr import evaluate_ocr
from bench import llm
from bench.plan import load, make_jobs
from bench.report import report
from bench.runner import run

__all__ = ["main"]


def _version() -> str:
    """Resolve the checkout version even when an older wheel is installed."""
    import tomllib
    from importlib.metadata import version

    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if project.is_file():
        with project.open("rb") as stream:
            metadata = tomllib.load(stream).get("project", {})
        if metadata.get("name") == "OboroLabs":
            return metadata["version"]
    return version("OboroLabs")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OboroLabs model benchmarks.")
    parser.add_argument("--version", action="version", version=f"OboroLabs {_version()}")
    commands = parser.add_subparsers(dest="command", required=True)

    plan_parser = commands.add_parser("plan", help="Validate a config and list warm job IDs.")
    plan_parser.add_argument("config", type=Path)

    run_parser = commands.add_parser("run", help="Submit new jobs and resume verified records.")
    run_parser.add_argument("config", type=Path)
    run_parser.add_argument("output", type=Path)
    run_parser.add_argument("--server", required=True, help="ComfyUI HTTP(S) base URL.")
    run_parser.add_argument("--phase", choices=(WARM, COLD), default=WARM)
    run_parser.add_argument("--profile", help="Select one configured profile.")
    run_parser.add_argument("--case", help="Select one configured case.")
    run_parser.add_argument("--fresh-server", action="store_true")
    run_parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)

    report_parser = commands.add_parser("report", help="Export timing and optional evaluator summaries.")
    report_parser.add_argument("output", type=Path)
    report_parser.add_argument("--scores", type=Path)
    report_parser.add_argument("--reference", help="Reference profile for paired deltas.")

    ocr_parser = commands.add_parser("ocr", help="Score single-line text rendering with Tesseract.")
    ocr_parser.add_argument("run_dir", type=Path)
    ocr_parser.add_argument("references", type=Path, help="CSV with case_id, language and text.")
    ocr_parser.add_argument("output", type=Path, help="Destination scores CSV.")

    hps_parser = commands.add_parser("hps", help="Score warm images using the optional HPS v2.0 evaluator.")
    hps_parser.add_argument("run_dir", type=Path)
    hps_parser.add_argument("checkpoint", type=Path, help="Pinned HPS_v2_compressed.pt checkpoint.")
    hps_parser.add_argument("output", type=Path, help="Destination scores CSV.")

    compbench_export = commands.add_parser(
        "compbench-export", help="Prepare inputs for the CompBench++ CLIP evaluator."
    )
    compbench_export.add_argument("run_dir", type=Path)
    compbench_export.add_argument("prompts", type=Path, help="CompBench++ non-spatial prompt list.")
    compbench_export.add_argument("bundle", type=Path, help="New output directory for evaluator inputs.")

    compbench_import = commands.add_parser("compbench-import", help="Convert CompBench++ CLIP results to a scores CSV.")
    compbench_import.add_argument("bundle", type=Path)
    compbench_import.add_argument("output", type=Path, help="Destination scores CSV.")
    for name, help_text in (("llm-report", "Compare qualified language-model timings."),
                            ("llm-export", "Normalize qualified measurements for sharing.")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("samples", type=Path, help="Local Stage 3 sample array or portable measurement bundle.")
    aria = commands.add_parser("aria-report", help="Compare Aria 1.1 Full and Lite on SBS Music Benchmark.")
    aria.add_argument("measurements", type=Path, help="Local Aria 1.1 test-results.json.")
    sbs = commands.add_parser("sbs-score", help="Replay all four SBS Music Benchmark tasks offline.")
    sbs.add_argument("dataset", type=Path, help="Local SBS-Music-Benchmark directory with jsonl/ tables.")
    sbs.add_argument("predictions", type=Path, help="Directory with triplet, caption and tag predictions.")
    clap_report = commands.add_parser("clap-report", help="Compare CLAP-SBS test measurements offline.")
    clap_report.add_argument("measurements", type=Path, help="Local held-out test-results.json.")
    clap = commands.add_parser("clap-test", help="Replay CLAP-SBS on held-out SBS audio and text.")
    clap.add_argument("dataset", type=Path, help="Local SBS-Music-Training directory.")
    clap.add_argument("--base", required=True, type=Path, help="Local LAION CLAP HTSAT unfused directory.")
    clap.add_argument("--model", required=True, type=Path, help="Local Oboro-CLAP-SBS Transformers bundle.")
    clap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    clap.add_argument("--progress", action="store_true", help="Write progress to stderr, keeping stdout as JSON.")
    clap.add_argument("--batch-size", type=int, default=24, help="Audio clips per batch (default 24).")
    muq = commands.add_parser("muq-test", help="Replay MuQ caption retrieval on frozen embeddings.")
    muq.add_argument("bank", type=Path, help="Local MuQ audio and caption embedding bank (NPZ).")
    muq.add_argument("--adapter", type=Path, help="Compare a fitted caption adapter with the original encoder.")
    muq.add_argument("--tag-covariance", type=Path,
                     help="Also rerank the first five adapted results using a training covariance NPZ.")
    music = commands.add_parser("music-test", help="Test a music retrieval profile on held-out SBS comparisons.")
    music.add_argument("dataset", type=Path, help="SBS-Music-Training dataset directory.")
    music.add_argument("--profile", required=True, choices=("mert", "mert-mixed", "clap", "music-clap", "muq", "hybrid", "custom"))
    music.add_argument("--axis", required=True, help="Similarity label, e.g. genre, melody or drum_rhythm.")
    music.add_argument("--weights", type=Path, help="Compare a Model Improvement Lab JSON head with its baseline.")
    return parser


def _run_benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    if args.phase == COLD and not (args.profile and args.case and args.fresh_server):
        parser.error("cold needs --profile, --case, and --fresh-server")

    plan, workflow = load(args.config)
    run(
        plan,
        workflow,
        args.output,
        args.server,
        args.phase,
        args.profile,
        args.case,
        args.timeout,
    )


def main() -> None:
    """Run the requested subcommand with consistent CLI error handling."""
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "plan":
            plan, _ = load(args.config)
            for job in make_jobs(plan):
                print(job["id"])
        elif args.command == "run":
            _run_benchmark(args, parser)
        elif args.command == "report":
            if args.reference and not args.scores:
                parser.error("--reference requires --scores")
            report(args.output, args.scores, args.reference)
        elif args.command == "ocr":
            evaluate_ocr(args.run_dir, args.references, args.output)
        elif args.command == "hps":
            evaluate_hps(args.run_dir, args.checkpoint, args.output)
        elif args.command in ("llm-report", "llm-export"):
            bundle = llm.read_measurements(json.loads(args.samples.read_text(encoding="utf-8")))
            result = llm.report(bundle) if args.command == "llm-report" else bundle
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "aria-report":
            from bench.aria_report import aria_report
            print(json.dumps(aria_report(args.measurements), indent=2, allow_nan=False))
        elif args.command == "sbs-score":
            from bench.sbs import score
            print(json.dumps(score(args.dataset, args.predictions), indent=2, allow_nan=False))
        elif args.command == "clap-report":
            from bench.clap_report import clap_report
            print(json.dumps(clap_report(args.measurements), indent=2, allow_nan=False))
        elif args.command == "clap-test":
            try:
                from bench.clap_inference import evaluate
            except ImportError:
                parser.exit(1, "clap-test needs the CLAP extra. Install with: pip install '.[clap]'\n")
            def progress(message):
                if args.progress:
                    print(message, file=sys.stderr, flush=True)

            result = evaluate(args.dataset, args.base, args.model, args.device, args.batch_size, progress)
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command in ("music-test", "muq-test"):
            try:
                if args.command == "muq-test":
                    from bench.muq import evaluate
                    result = evaluate(args.bank, args.adapter, args.tag_covariance)
                else:
                    from bench.music import evaluate
                    result = evaluate(args.dataset, args.profile, args.axis, args.weights)
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                parser.exit(1, f"{args.command} requires NumPy. Install the music extra with: pip install '.[music]'\n")
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "compbench-export":
            export_compbench(args.run_dir, args.prompts, args.bundle)
        else:
            import_compbench(args.bundle, args.output)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        if args.command == "aria-report":
            parser.exit(1, "bench: unreadable or invalid Aria 1.1 test measurements\n")
        if args.command == "sbs-score":
            parser.exit(1, "bench: check SBS benchmark table hashes and all three prediction files\n")
        if args.command == "clap-test" and isinstance(exc, OSError):
            parser.exit(1, "bench: cannot read local CLAP-SBS inputs. Check the dataset and model directories.\n")
        if args.command == "muq-test" and isinstance(exc, OSError):
            parser.exit(1, "bench: cannot read local MuQ inputs. Check the embedding bank and adapter.\n")
        if args.command == "clap-report":
            parser.exit(1, "bench: unreadable or invalid CLAP-SBS test measurements\n")
        if args.command in ("llm-report", "llm-export"):
            parser.exit(1, "bench: unreadable or invalid language model measurements\n")
        parser.exit(1, f"bench: {exc}\n")
