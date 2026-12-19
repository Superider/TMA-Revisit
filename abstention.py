"""Paired tests of unsupported answers and abstentions with sufficient evidence."""
import argparse
import json
from pathlib import Path
from chat_eval import grade, serve
from measure3 import TAGS, HERE, model


def cases():
    for i, line in enumerate((HERE / "abstention.txt").read_text().splitlines()):
        context, evidence, question, answer = line.split("|")
        for flag in (i % 2, 1-i % 2):
            passage = context + (" " + evidence if flag else "")
            yield (f"Use only this passage. If the answer is missing, reply UNKNOWN. "
                   f"Otherwise reply with only one word or number. Passage: {passage} Question: {question}",
                   bool(flag), answer.lower() if flag else "unknown")


def run(args):
    folder = args.root / "p3"
    for tag in TAGS:
        output = folder / (tag + ".grounding")
        if output.exists():
            raise FileExistsError(output)
        rows = []
        with serve(args.server, model(args.root, args.source, tag), args.device, folder) as chat:
            for prompt, given, expected in cases():
                text = chat([dict(role="user", content=prompt)], 12)
                rows.append(dict(given=given, reply=text, correct=grade(text, expected)))
        output.write_text(json.dumps(rows, indent=2))
        print(tag, [sum(r["correct"] for r in rows if r["given"] == g) for g in (False, True)], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("server", type=Path)
    p.add_argument("--device", type=int, required=True)
    run(p.parse_args())
