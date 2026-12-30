"""Blind seed-only comparisons with an explicit boundary between listeners and predictions."""

import argparse
import base64
import hashlib
import itertools
import json
import re
import wave
from collections import defaultdict
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def audit(root):
    """The producer declares shared controls. Never infer seed changes from filenames."""
    groups = json.loads((root / "groups.json").read_text())
    if not groups:
        raise ValueError("Empty experiment")
    seen = set()
    audio = set()
    for group in groups:
        c = group["control"]
        key = fingerprint(c)
        if (
            key in seen
            or not c["script"].strip()
            or not re.fullmatch("[a-z]{2,3}", c["language"])
        ):
            raise ValueError("Missing or repeated controls")
        seen.add(key)
        if any(
            not re.fullmatch("[0-9a-f]{64}", c[k]) for k in ("checkpoint", "config")
        ):
            raise ValueError("Expected pinned model and configuration")
        if type(c["voice"]) is not int or c["voice"] < 0:
            raise ValueError("Missing voice")
        settings = c["settings"]
        for field in (
            "runtime",
            "phones",
            "provider",
            "threads",
            "scales",
            "rate",
            "format",
        ):
            if not settings.get(field):
                raise ValueError("Incomplete settings")
        if settings["format"] != "PCM_16" or "seed" in settings:
            raise ValueError("Expected fixed PCM_16 settings without seed")
        seeds = set()
        for t in group["takes"]:
            if (
                set(t) != {"file", "sha256", "seed"}
                or type(t["seed"]) is not int
                or t["seed"] in seeds
            ):
                raise ValueError("Only distinct seeds may vary")
            seeds.add(t["seed"])
            p = root / t["file"]
            if (
                p.resolve().parent != root.resolve()
                or p.suffix != ".wav"
                or p.is_symlink()
            ):
                raise ValueError("Expected a local WAV")
            if hashlib.sha256(p.read_bytes()).hexdigest() != t["sha256"]:
                raise ValueError("Changed recording")
            with wave.open(str(p)) as w:
                if (
                    w.getparams()[:3] != (1, 2, settings["rate"])
                    or not 0.5 <= w.getnframes() / w.getframerate() <= 30
                ):
                    raise ValueError("Unexpected audio format or duration")
                frames = w.readframes(w.getnframes())
                if len(frames) != 2 * w.getnframes() or not any(frames):
                    raise ValueError("Empty or truncated audio")
                digest = hashlib.sha256(frames).hexdigest()
                if digest in audio:
                    raise ValueError("Duplicate samples")
                audio.add(digest)
        if len(seeds) < 2:
            raise ValueError("Need two or more seeds")
    return groups


def schedule(groups):
    by_voice = defaultdict(list)
    for group in groups:
        c = group["control"]
        by_voice[c["language"], c["checkpoint"], c["voice"]].append(group)
    packs = {}
    for i, ((lang, _, _), lines) in enumerate(sorted(by_voice.items()), 1):
        rounds = defaultdict(list)
        for line, group in enumerate(lines):
            takes = sorted(group["takes"], key=lambda t: t["seed"])
            pairs = list(itertools.combinations(takes, 2))
            for j, (a, b) in enumerate(pairs):
                rounds[(j + line) % len(pairs)].append((a, b))
        for j, pairs in sorted(rounds.items()):
            for start in range(0, len(pairs), 4):
                batch = pairs[start : start + 4]
                name = f"{lang}-{i}-{j + 1}-{start // 4 + 1}"
                packs[name] = batch
    return packs


def prepare(root, packs):
    target = root / "packs"
    target.mkdir(exist_ok=True)
    template = Path(__file__).with_name("seeds.html").read_text()
    for name, pairs in packs.items():
        payload = []
        for pair in pairs:
            payload.append(
                [
                    {
                        "id": t["sha256"],
                        "wav": base64.b64encode(
                            (root / t["file"]).read_bytes()
                        ).decode(),
                    }
                    for t in pair
                ]
            )
        html = template.replace("PACK_NAME", name).replace(
            "PACK_DATA", json.dumps(payload)
        )
        (target / (name + ".html")).write_text(html)
    return {"packs": len(packs), "comparisons": sum(map(len, packs.values()))}


def collect(packs, files):
    ballots = set()
    votes = defaultdict(list)
    for path in files:
        data = json.loads(path.read_text())
        session = data["session"]
        if not re.fullmatch("[0-9a-f]{32}", session) or session in ballots:
            raise ValueError("Duplicate or invalid ballot")
        ballots.add(session)
        pack = packs[data["pack"]]
        expected = {frozenset(t["sha256"] for t in pair) for pair in pack}
        for v in data["votes"]:
            pair = frozenset((v["a"], v["b"]))
            if pair not in expected or v["choice"] not in ("a", "b", "tie"):
                raise ValueError("Invalid or repeated comparison")
            expected.remove(pair)
            votes[pair].append(None if v["choice"] == "tie" else v[v["choice"]])
        if expected:
            raise ValueError("Incomplete ballot")
    return votes


def benchmark(root, groups, packs, weights, files):
    import numpy as np

    from .earshot2 import features, load_weights, predict
    from .specialists import audio

    votes = collect(packs, files)
    takes = [t for group in groups for t in group["takes"]]
    x = np.stack([features(audio(root / t["file"])) for t in takes])
    result = {
        "pairs": sum(map(len, packs.values())),
        "rated_pairs": len(votes),
        "ballots": len(files),
        "ties": sum(v.count(None) for v in votes.values()),
        "models": [],
        "advisory": True,
    }
    for path in weights:
        model = load_weights(path, tasks=("somos", "somos-residual"))
        values = predict(model, x)
        task = model["task"]
        del model
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite score")
        scores = {t["sha256"]: float(v) for t, v in zip(takes, values, strict=True)}
        correct = total = 0
        for pair, choices in votes.items():
            a, b = pair
            for chosen in choices:
                if chosen is not None:
                    total += 1
                    correct += int(scores[chosen] > scores[b if a == chosen else a])
        # Archive all predictions before votes arrive. Never embed them in a ballot.
        result["models"].append(
            {
                "task": task,
                "relative_scores": {
                    t["file"]: scores[t["sha256"]]
                    - sum(scores[s["sha256"]] for s in g["takes"]) / len(g["takes"])
                    for g in groups
                    for t in g["takes"]
                },
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "decisive_votes": total,
                "correct": correct,
                "agreement": correct / total if total else None,
            }
        )
    if len(weights) == 2:
        result["review_queue"] = prioritize(packs, result["models"], votes)
    return result


def prioritize(packs, models, votes):
    """Cover every pack, starting with disagreements. Partial results are selected."""
    first, second = (m["relative_scores"] for m in models)
    queue = []
    for name, pairs in packs.items():
        differing = 0
        for a, b in pairs:
            i, j = a["file"], b["file"]
            differing += int((first[i] - first[j]) * (second[i] - second[j]) < 0)
        ballots = len(votes.get(frozenset(t["sha256"] for t in pairs[0]), []))
        queue.append({"pack": name, "ballots": ballots, "disagreements": differing})
    return sorted(queue, key=lambda r: (r["ballots"], -r["disagreements"], r["pack"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path, nargs="+")
    parser.add_argument("--votes", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--inbox", type=Path, help="Read matching ballot downloads only"
    )
    args = parser.parse_args()
    try:
        groups = audit(args.root)
        packs = schedule(groups)
        if args.action == "prepare":
            result = prepare(args.root, packs)
        else:
            if not args.weights:
                from .rank import bundled

                args.weights = [bundled("seed-study"), bundled("naturalness")]
            if args.inbox:
                if not args.inbox.is_dir():
                    parser.error("Missing inbox")
                for name in packs:
                    args.votes.extend(
                        p
                        for p in sorted(args.inbox.glob(f"earshot-{name}-*.json"))
                        if p.is_file() and not p.is_symlink()
                    )
            result = benchmark(args.root, groups, packs, args.weights, args.votes)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, OSError, wave.Error, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
