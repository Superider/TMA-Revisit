"""Run the Granite sweep in a fresh directory and save portable measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from choices import examples, evaluate
from score import compare, speed

HERE = Path(__file__).resolve().parent
TAGS = ["base", "c2", "c1", "c4", "c6", "c8"]
CONTROLS = {"b2": "blocks", "r0": "repack"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report(folder, original):
    results = {}
    for tag in TAGS + list(CONTROLS):
        model = original if tag == "base" else folder / (tag + ".gguf")
        r = compare(folder / "base.bin", folder / (tag + ".bin"))
        r["bytes"] = model.stat().st_size
        r["drop_blocks"] = 0 if tag == "base" else int(tag[1:])
        r["choice"] = evaluate(folder / (tag + ".choices"))
        if tag not in CONTROLS:
            paths = [folder / (tag + k + ".txt") for k in ("12" if tag == "base" else "ab")]
            r.update(speed(paths))
            r["timings"] = [p.read_text().splitlines() for p in paths]
        log = (folder / (tag + ".log")).read_bytes()
        log = log.decode("utf-16" if log.startswith(b"\xff\xfe") else "utf8", errors="replace")
        match = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB", log)
        r["cuda_model_mib"] = float(match[1]) if match else None
        results[tag] = r
    return {"source_sha256": digest(original), "models": results}


def run(args):
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRA_", "TMA_", "LLAMA_ARG_"))}
    env.update(CUDA_VISIBLE_DEVICES=args.device, TRA_TIJ="0")
    original = folder / "base.gguf"
    shutil.copyfile(args.source, original)
    probe = args.probe.resolve()

    def execute(tag, mode, inputs, output):
        model = folder / (tag + ".gguf")
        with (folder / (output.rsplit(".", 1)[0] + "." + mode + ".log")).open("wb") as log:
            subprocess.run([probe, mode, model, inputs, folder / output],
                           cwd=folder, env=env, stderr=log, check=True)
        if mode == "logits":
            (folder / (tag + ".logits.log")).rename(folder / (tag + ".log"))

    def build(tag):
        subprocess.run([sys.executable, HERE / "reduce.py", original, folder / "energy.bin",
                        folder / (tag + ".gguf"), "--drop", tag[1:],
                        "--method", CONTROLS.get(tag, "channels"),
                        "--library", args.library.resolve()], cwd=folder, env=env, check=True)

    execute("base", "capture", HERE / "calibration.txt", "energy.bin")
    for tag in TAGS:
        if tag != "base":
            build(tag)
        execute(tag, "logits", HERE / "evaluation.txt", tag + ".bin")
        execute(tag, "speed", HERE / "prompts.txt", tag + ("1.txt" if tag == "base" else "a.txt"))
    for tag in reversed(TAGS):
        execute(tag, "speed", HERE / "prompts.txt", tag + ("2.txt" if tag == "base" else "b.txt"))
    for tag in CONTROLS:
        build(tag)
        execute(tag, "logits", HERE / "evaluation.txt", tag + ".bin")
    inputs = folder / "choices.txt"
    inputs.write_text("".join(q + "\n" for q, _ in examples()), encoding="ascii")
    for tag in TAGS + list(CONTROLS):
        execute(tag, "choice", inputs, tag + ".choices")
    return report(folder, original)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--device", required=True, help="single CUDA device ordinal")
    args = p.parse_args()
    if not args.device.isdecimal():
        p.error("specify one nonnegative device number")
    result = run(args)
    (args.folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
