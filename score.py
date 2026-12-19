"""Compare next-token distributions on identical teacher-forced contexts."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with path.open("rb") as f:
        while True:
            header = np.fromfile(f, "<i4", 2)
            if not len(header):
                return
            if len(header) != 2:
                raise ValueError("truncated header")
            v, n = map(int, header)
            if not 2 <= n <= 512 or not 1 < v <= 250000:
                raise ValueError("bad dimensions")
            ids = np.fromfile(f, "<i4", n)
            logits = np.fromfile(f, "<f4", (n-1)*v).reshape(n-1, v)
            if np.any(ids < 0) or np.any(ids >= v) or not np.isfinite(logits).all():
                raise ValueError("invalid logits or tokens")
            yield ids, logits


def log_probs(x):
    y = x.astype(np.float64) - x.max(axis=1, keepdims=True)
    return y - np.log(np.exp(y).sum(axis=1, keepdims=True))


def compare(base, candidate):
    n = agree = correct = 0
    loss = kl = 0.0
    for (ids, a), (other, b) in zip(read(base), read(candidate), strict=True):
        if not np.array_equal(ids, other) or a.shape != b.shape:
            raise ValueError("different tokenization")
        p, q = log_probs(a), log_probs(b)
        pred = b.argmax(axis=1)
        n += len(pred)
        agree += int(np.sum(pred == a.argmax(axis=1)))
        correct += int(np.sum(pred == ids[1:]))
        loss -= float(q[np.arange(len(pred)), ids[1:]].sum())
        kl += float((np.exp(p)*(p-q)).sum())
    if not n:
        raise ValueError("empty input")
    return dict(tokens=n, perplexity=float(np.exp(loss/n)), kl=kl/n,
                top1_agreement=agree/n, next_token_accuracy=correct/n)


def speed(files):
    times = [np.loadtxt(f, ndmin=2) for f in files]
    if not all(t.shape == times[0].shape and np.array_equal(t[:, :2], times[0][:, :2])
               and np.isfinite(t).all() and (t > 0).all() for t in times):
        raise ValueError("timing mismatch")
    return dict(rounds=[float(t[:, 1].sum()/t[:, 2].sum()) for t in times],
                pooled=float(sum(t[:, 1].sum() for t in times)/sum(t[:, 2].sum() for t in times)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("timings", type=Path, nargs="*")
    args = p.parse_args()
    result = compare(args.reference, args.candidate)
    if args.timings:
        result.update(speed(args.timings))
    print(json.dumps(result, indent=2))
