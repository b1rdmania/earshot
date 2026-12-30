"""Earshot command line."""

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from .assets import ROOT, verify
from .batch import benchmark, compare, evaluate, export, intelligibility
from .core import SUITES


def stream(source, seconds, suite, **kwargs):
    """Read complete windows from mono 16 kHz little-endian signed PCM16."""
    if not 0.1 <= seconds <= 60:
        raise ValueError("Window must be 0.1–60 seconds")
    size = 2 * round(seconds * 16000)
    with tempfile.TemporaryDirectory() as temp:
        clip = Path(temp) / "window.wav"
        start = 0
        while True:
            data = source.read(size)
            if len(data) < size:
                break
            with wave.open(str(clip), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(data)
            yield dict(start=start / 32000, **evaluate(clip, suite, **kwargs))
            start += len(data)


def parser():
    p = argparse.ArgumentParser(
        prog="earshot", description="Listen locally and compare audio changes."
    )
    cmds = p.add_subparsers(dest="cmd", required=True)
    cmds.add_parser("setup", help="Download and verify the optional Jev assets")
    cmds.add_parser("doctor", help="Check assets, GPU and the reference prediction")
    from .specialists import MODELS

    setup = cmds.add_parser("setup-models", help="Fetch selected specialist weights")
    setup.add_argument("names", nargs="+", choices=[*MODELS, "whisper"])
    ranking = cmds.add_parser(
        "rank", help="Compare takes of one line (non-commercial research)"
    )
    ranking.add_argument("clips", type=Path, nargs="+")
    ranking.add_argument(
        "--json",
        action="store_true",
        help="Return relative scores and a nullable preference",
    )
    ranking.add_argument("--weights", type=Path, help="Use custom take-ranking weights")
    e = cmds.add_parser("evaluate", help="Apply render policy and return JSON")
    for command in (setup, e):
        command.add_argument("--models", type=Path, default=Path("local/models"))
    e.add_argument("path", type=Path)
    e.add_argument("--json", action="store_true", help="JSON is the default")
    e.add_argument("--profile", choices=["auto", "mix", "speech"], default="auto")
    e.add_argument("--reference", type=Path)
    script = e.add_mutually_exclusive_group()
    script.add_argument("--transcript")
    script.add_argument(
        "--script", type=Path, help="Read expected words from a UTF-8 file"
    )
    e.add_argument(
        "--dcn",
        type=Path,
        metavar="DIR",
        help="Add an offline DCN second opinion from a trusted local bundle",
    )
    e.add_argument("--language", default="en")
    e.add_argument("--mos", choices=["utmos", "dns"], nargs="+", default=[])
    e.add_argument(
        "--glitches",
        action="store_true",
        help="Report possible PCM impulses, internal gaps and exact repeats (advisory)",
    )
    e.add_argument("--speaker", action="store_true")
    e.add_argument("--max-wer", type=float)
    e.add_argument(
        "--max-missing-words", type=int, help="Maximum consecutive script words omitted"
    )
    e.add_argument(
        "--require-phrase",
        action="append",
        default=[],
        help="Require every occurrence of this script phrase (repeatable)",
    )
    e.add_argument("--max-duration-delta", type=float, metavar="SECONDS")
    m = cmds.add_parser(
        "mix", help="Inspect original PCM channels and mono compatibility"
    )
    m.add_argument("path", type=Path)
    for command in (m, e):
        command.add_argument("--seconds", type=float, default=5)
        command.add_argument("--max-mono-loss", type=float, default=12)
        command.add_argument(
            "--fail-on",
            nargs="+",
            choices=["silence", "full_scale", "mono_loss", "mono_null"],
            default=[],
        )
    s = cmds.add_parser("studio", help="Launch the loopback-only browser interface")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-open", action="store_true")
    r = cmds.add_parser("report", help="Rebuild HTML and CSV from a saved run")
    r.add_argument("run", type=Path, nargs="?", default=Path("local/results/run.json"))
    r.add_argument("--output", type=Path)
    for name, default, help_text in [
        ("listen", "classify", "Ask a question about one WAV"),
        ("bench", "intelligibility", "Run a suite over a directory"),
        ("compare", "quality", "Compare matching baseline and candidate WAV files"),
        ("stream", "activity", "Score consecutive PCM16 windows from stdin"),
    ]:
        c = cmds.add_parser(name, help=help_text)
        suites = [*SUITES]
        if name != "compare":
            suites.append("signal")
        if name in ("bench", "compare"):
            suites.append("intelligibility")
            c.add_argument("--pairs", nargs="+")
        if name == "bench":
            c.add_argument("--blind-only", action="store_true")
        if name == "stream":
            c.add_argument("--seconds", type=float, default=2)
        else:
            c.add_argument("path", type=Path)
        if name in ("bench", "compare"):
            c.add_argument("--output", type=Path, default=Path("local/results"))
        if name == "compare":
            c.add_argument("candidate", type=Path)
            c.add_argument(
                "--json",
                action="store_true",
                help="Print a compact machine-readable comparison",
            )
            c.add_argument("--target", help="Choice whose probability should increase")
            c.add_argument("--tolerance", type=float, default=0)
            c.add_argument("--fail-on-regression", action="store_true")
        c.add_argument("--suite", choices=suites, default=default)
        if name == "listen":
            c.add_argument(
                "--also",
                nargs="+",
                choices=[
                    k for k, (_, labels) in SUITES.items() if labels and k != "speaker"
                ],
                help="Ask additional preset questions with the same cached audio",
            )
        c.add_argument("--question")
        c.add_argument("--choices", nargs="+")
        c.add_argument("--reference", type=Path)
        c.add_argument(
            "--order", choices=["fixed", "balanced", "all"], default="balanced"
        )
    return p


def run(a):
    if a.cmd == "rank":
        from .rank import rank, summary

        result = rank(a.clips, weights=a.weights)
        print(json.dumps(result, allow_nan=False) if a.json else summary(result))
        return 0
    if a.cmd == "setup-models":
        from .specialists import weights

        for name in a.names:
            print(weights(a.models, name, True))
        return
    if a.cmd == "evaluate":
        from .agent import assess

        try:
            data = assess(a)
            print(json.dumps(data, allow_nan=False))
            return int(data["verdict"] == "retry")
        except Exception as exc:
            print(json.dumps(dict(schema=1, verdict="error", error=str(exc))))
            return 2
    if a.cmd == "mix":
        from .mix import inspect_mix

        data = inspect_mix(a.path, a.seconds, a.max_mono_loss)
        print(json.dumps(data, allow_nan=False))
        return int(
            any(set(a.fail_on).intersection(row["flags"]) for row in data["windows"])
        )
    if a.cmd == "studio":
        from .studio import serve

        return serve(a.port, not a.no_open)
    if a.cmd == "setup":
        verify(download=True)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(ROOT / "5-200461-A-11.wav"),
                "-ar",
                "16000",
                "-ac",
                "1",
                str(ROOT / "waves16.wav"),
            ],
            check=True,
        )
        print("Verified assets in", ROOT)
        return
    if a.cmd == "doctor":
        from .native import reference
        from .core import engine

        reference(engine())
        print("Reference check passed")
        return
    if a.cmd == "report":
        data = json.loads(a.run.read_text())
        if (
            not isinstance(data, dict)
            or "suite" not in data
            or not ("changes" in data or "clips" in data)
        ):
            raise ValueError("Expected a batch or comparison run.json")
        export(data, a.output or a.run.parent)
        print((a.output or a.run.parent) / "report.html")
        return
    opts = dict(
        question=a.question, choices=a.choices, order=a.order, reference=a.reference
    )
    if a.cmd == "stream":
        for row in stream(sys.stdin.buffer, a.seconds, a.suite, **opts):
            print(json.dumps(row), flush=True)
        return
    if a.cmd == "listen":
        if a.also:
            names = [a.suite, *a.also]
            if len(names) != len(set(names)):
                raise ValueError("Use each listening suite once")
            results = {a.suite: evaluate(a.path, a.suite, **opts)}
            for suite in a.also:
                results[suite] = evaluate(a.path, suite, order=a.order)
            if len({item["signal"]["sha256"] for item in results.values()}) != 1:
                raise ValueError("Input changed between questions")
            print(json.dumps(results, indent=2))
        else:
            print(json.dumps(evaluate(a.path, a.suite, **opts), indent=2))
        return
    if (
        a.cmd == "compare"
        and a.suite not in ("quality", "naturalness", "intelligibility")
        and not a.target
    ):
        raise ValueError("Use --target to specify the desired answer")
    if a.suite == "intelligibility":
        from .bench import build, DEFAULT

        if a.question or a.choices or a.reference or a.order != "balanced":
            raise ValueError(
                "Use --pairs for the fixed six-order intelligibility protocol"
            )
        if a.cmd == "bench":
            return build(a.path, a.pairs or DEFAULT, a.output, not a.blind_only)
        if a.target:
            raise ValueError("Intelligibility uses each filename as its target")
        data = compare(
            intelligibility(a.path, a.pairs or DEFAULT),
            intelligibility(a.candidate, a.pairs or DEFAULT),
            None,
            a.tolerance,
        )
    elif a.pairs or getattr(a, "blind_only", False):
        raise ValueError("--blind-only and --pairs require intelligibility")
    else:
        data = benchmark(a.path, a.suite, **opts)
        if a.cmd == "compare":
            data = compare(
                data, benchmark(a.candidate, a.suite, **opts), a.target, a.tolerance
            )
    export(data, a.output)
    if a.cmd == "compare" and a.json:
        print(
            json.dumps(
                {k: v for k, v in data.items() if k not in ("baseline", "candidate")},
                allow_nan=False,
            )
        )
    elif a.cmd == "compare":
        print(
            f"{data['regressions']} regressions, mean change {data['mean_delta']:+.4f}"
        )
    if a.cmd != "compare" or not a.json:
        print(a.output / "report.html")
    if a.cmd == "compare" and a.fail_on_regression and data["regressions"]:
        return 1


def main():
    try:
        raise SystemExit(run(parser().parse_args()))
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        EOFError,
        wave.Error,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Earshot error: {exc}", file=sys.stderr)
        sys.exit(2)
