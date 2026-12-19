"""Generate two balanced orders per question or score probe choice outputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def examples():
    rows = Path(__file__).with_name("questions.txt").read_text().splitlines()
    for i, row in enumerate(rows):
        q, *answers = row.split("|")
        for rotation in (0, 2):
            target = (i + rotation) % 4
            order = answers[-target:] + answers[:-target]
            labels = " ".join(f"{letter}) {a}" for letter, a in zip("ABCD", order, strict=True))
            yield f"Question: {q} {labels} Answer:", target


def evaluate(path):
    keys = np.array([i for _, i in examples()])
    logits = np.loadtxt(path)
    if logits.shape != (len(keys), 4) or not np.isfinite(logits).all():
        raise ValueError("incomplete scores")
    predicted = logits.argmax(axis=1)
    correct = (predicted == keys).reshape(-1, 2)
    return dict(correct=int(correct.sum()), both=int(correct.all(axis=1).sum()),
                total=len(keys), predictions="".join("ABCD"[i] for i in predicted))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", nargs="*", type=Path)
    args = p.parse_args()
    if args.scores:
        print(json.dumps({f.stem: evaluate(f) for f in args.scores}, indent=2))
    else:
        for text, _ in examples():
            print(text)
