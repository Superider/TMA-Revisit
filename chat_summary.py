"""Summarize only the authored probes. Never read private replays."""
from pathlib import Path
import argparse
import json
from abstention import cases
from chat_eval import grade
from measure3 import HERE, TAGS


def collect(folder):
    questions = [line.split("|") for line in (HERE / "short_answers.txt").read_text().splitlines()]
    results = {}
    for tag in TAGS:
        short = json.loads((folder / (tag + ".answers")).read_text())
        grounded = json.loads((folder / (tag + ".grounding")).read_text())
        by_topic = {}
        for row, (category, _, key) in zip(short, questions, strict=True):
            if category != row["category"] or row["correct"] != grade(row["answer"], key):
                raise ValueError("question order or score mismatch")
            by_topic[category] = by_topic.get(category, 0) + int(row["correct"])
        for row, (_, given, key) in zip(grounded, cases(), strict=True):
            if given != row["given"] or row["correct"] != grade(row["reply"], key):
                raise ValueError("passage order or score mismatch")
        results[tag] = dict(exact=sum(by_topic.values()), by_topic=by_topic,
                            abstained_when_missing=sum(r["correct"] for r in grounded if not r["given"]),
                            correct_when_given=sum(r["correct"] for r in grounded if r["given"]),
                            short=[r["answer"] for r in short], paired=[r["reply"] for r in grounded])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    data = collect(folder)
    (folder / "chat-results.json").write_text(json.dumps(data, indent=2) + "\n")
    for name, row in data.items():
        print(name, row["exact"], row["abstained_when_missing"], row["correct_when_given"])
