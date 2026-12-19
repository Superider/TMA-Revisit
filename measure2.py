"""Measure every Phase 2 variant through the same array-aware probe."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import numpy as np
from choices import evaluate, examples
from phase2 import allocate
from score import compare, speed

HERE = Path(__file__).resolve().parent
TAGS = ("base", "c2", "e2", "a2", "ac2", "c6", "a6")


def invoke(exe, model, mode, corpus, dest, device, extra=()):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRA_", "TMA_", "LLAMA_ARG_"))}
    env.update(CUDA_VISIBLE_DEVICES=str(device), TRA_TIJ="0")
    with Path(str(dest) + ".log").open("xb") as log:
        subprocess.run([exe, mode, model, corpus, dest, *extra],
                       env=env, stderr=log, check=True)


def measure(root, original, probe, device, mode, prefix=""):
    folder = root / "p2"
    choices = folder / "test.txt"
    if not choices.exists():
        choices.write_text("".join(q + "\n" for q, _ in examples()), encoding="ascii")
    def case(tag, task, corpus, suffix):
        model = original if tag == "base" else (root if tag in ("c2", "c6") else folder) / (tag + ".gguf")
        dest = folder / (prefix + tag + "." + suffix)
        invoke(probe, model, task, corpus, dest, device)
    if mode == "quality":
        for tag in TAGS:
            case(tag, "logits", HERE / "evaluation.txt", "eval")
            case(tag, "logits", HERE / "holdout.txt", "hold")
            case(tag, "choice", choices, "quiz")
            print(tag, evaluate(folder / (prefix + tag + ".quiz"))["correct"], flush=True)
    elif mode == "speed":
        for r, tags in enumerate([TAGS, reversed(TAGS)]):
            for tag in tags:
                case(tag, "speed", HERE / "prompts.txt", f"time{r}")
                print(tag, r, flush=True)
    elif mode == "control":
        case("e6", "speed", HERE / "prompts.txt", "time0")
        case("e6", "logits", HERE / "evaluation.txt", "eval")
        case("e6", "logits", HERE / "holdout.txt", "hold")
        case("e6", "choice", choices, "quiz")
        case("e6", "speed", HERE / "prompts.txt", "time1")


def summarize(root, original, prefix=""):
    folder = root / "p2"
    results = json.loads((folder / "sensitivity.json").read_text())
    scores = np.load(folder / "e2.npz")["scores"]
    results["blocks6"] = allocate(scores, np.array(results["kl"]), 6).tolist()
    results["masks"] = [compare(folder / "masked.0", folder / f"masked.{i}") for i in (1, 2, 3)]
    for tag in (*TAGS, "e6"):
        model = original if tag == "base" else (root if tag in ("c2", "c6") else folder) / (tag + ".gguf")
        result = dict(size=model.stat().st_size, quiz=evaluate(folder / (prefix + tag + ".quiz")))
        for suffix in ("eval", "hold"):
            result[suffix] = compare(folder / (prefix + "base." + suffix), folder / (prefix + tag + "." + suffix))
        timed = (prefix if tag == "e6" else "") + tag
        times = [folder / f"{timed}.time{r}" for r in (0, 1)]
        result.update(speed(times))
        result["timings"] = [t.read_text().splitlines() for t in times]
        log = (folder / (timed + ".time0.log")).read_text(errors="replace")
        match = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB", log)
        result["cuda_model_mib"] = float(match[1]) if match else None
        results[tag] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["quality", "speed", "control", "report"])
    p.add_argument("root", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--repeat-quality", action="store_true",
                   help="save or read a second quality run alongside the first")
    args = p.parse_args()
    prefix = "repeat." if args.repeat_quality else ""
    if args.mode == "speed" and prefix:
        p.error("repeat flag does not apply to the main timing sweep")
    if args.mode == "report":
        path = args.root / "p2" / (prefix + "report.json")
        path.write_text(json.dumps(summarize(args.root, args.original, prefix), indent=2) + "\n")
    else:
        measure(args.root, args.original, args.probe, args.device, args.mode, prefix)
