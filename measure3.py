"""Paired CUDA runs. Run after depth.py and the Phase 2 adaptive conversions."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from choices import examples, evaluate
from measure2 import HERE, invoke
from score import compare, speed

TAGS = ("base", "a6", "a4", "a5", "m5", "r5")


def model(root, source, tag):
    if tag == "base":
        return source
    return root / ("p2" if tag == "a6" else "p3") / (tag + ".gguf")


def quality(root, source, probe, device, tags):
    out = root / "p3"
    questions = out / "quiz.txt"
    questions.write_text("".join(q + "\n" for q, _ in examples()), encoding="ascii")
    for tag in tags:
        path = model(root, source, tag)
        for mode, text, suffix in (("logits", HERE / "evaluation.txt", "eval"),
                                   ("logits", HERE / "holdout.txt", "hold"),
                                   ("choice", questions, "quiz")):
            invoke(probe, path, mode, text, out / (tag + "." + suffix), device)
        print(tag, evaluate(out / (tag + ".quiz"))["correct"], flush=True)


def timings(root, source, probe, device):
    for i, order in enumerate((TAGS, reversed(TAGS))):
        for tag in order:
            output = root / "p3" / f"{tag}.time{i}"
            invoke(probe, model(root, source, tag), "speed", HERE / "prompts.txt", output, device)
            print(tag, i, speed([output]), flush=True)


def report(root, source):
    out = root / "p3"
    result = json.loads((out / "allocation.json").read_text())
    answers = np.array([i for _, i in examples()])
    for tag in TAGS:
        quiz = evaluate(out / (tag + ".quiz"))
        ok = np.array(["ABCD".index(x) for x in quiz["predictions"]]) == answers
        if tag == "base":
            baseline = ok
        quiz.update(retained=int((ok & baseline).sum()), gained=int((ok & ~baseline).sum()))
        paths = [out / f"{tag}.time{i}" for i in range(2)]
        item = dict(quiz=quiz, timings=[f.read_text().splitlines() for f in paths],
                    size=model(root, source, tag).stat().st_size, **speed(paths))
        for path in paths:
            log = Path(str(path) + ".log").read_text(errors="replace")
            if "offloaded 41/41 layers" not in log:
                raise ValueError(f"check GPU offload for {path}")
            match = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB", log)
            item["cuda_model_mib"] = float(match[1]) if match else None
        if tag != "base":
            item["relative_tps"] = item["pooled"] / result["base"]["pooled"]
        for key in ("eval", "hold"):
            item[key] = compare(out / ("base." + key), out / (tag + "." + key))
        result[tag] = item
        print(tag, item["pooled"], quiz["correct"], item["hold"]["perplexity"], flush=True)
    (out / "phase3-results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("quality", "speed", "report"))
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    args = p.parse_args()
    if args.mode == "quality":
        quality(args.root, args.source, args.probe, args.device, args.tags)
    elif args.mode == "speed":
        timings(args.root, args.source, args.probe, args.device)
    else:
        report(args.root, args.source)
