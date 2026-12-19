"""Phase 2 calibration, allocation and intervention helpers. See PHASE2.md."""
from pathlib import Path
import json
import numpy as np

from reduce import WIDTH, LAYERS, select
from score import read, log_probs


def moments(trace):
    counts = np.zeros(LAYERS, dtype=int)
    sums = np.zeros((LAYERS, WIDTH))
    energy = np.zeros_like(sums)
    with trace.open("rb") as f:
        while True:
            header = np.fromfile(f, "<i4", 2)
            if not len(header):
                break
            layer, n = map(int, header)
            if not 0 <= layer < LAYERS or not 1 <= n <= 512:
                raise ValueError("invalid trace")
            h = np.fromfile(f, "<f4", n * WIDTH).reshape(n, WIDTH)
            if not np.isfinite(h).all():
                raise ValueError("nonfinite trace")
            counts[layer] += n
            sums[layer] += h.sum(axis=0, dtype=np.float64)
            energy[layer] += np.einsum("ij,ij->j", h, h, dtype=np.float64)
    if counts.min() == 0 or counts.min() != counts.max():
        raise ValueError("incomplete trace")
    return sums / counts[0], energy, int(counts[0])


def keep_mask(scores, budget):
    a = np.ones((LAYERS, WIDTH), dtype=np.uint8)
    if len(budget) != LAYERS:
        raise ValueError("incorrect budget length")
    for i, k in enumerate(budget):
        if k:
            a[i] = 0
            a[i, select(scores[i], k, "channels")] = 1
    return a


def screen_masks(indices):
    if indices.shape != (LAYERS, WIDTH - 512):
        raise ValueError("need the phase 1 c2 indices")
    a = np.ones((LAYERS + 1, LAYERS, WIDTH), dtype=np.uint8)
    for i, keep in enumerate(indices):
        a[i+1, i] = 0
        a[i+1, i, keep] = 1
    return a


def screen_kl(root):
    ref = [(ids, log_probs(v)) for ids, v in read(root / "dev.0")]
    tokens = sum(len(p) for _, p in ref)
    kl = []
    for i in range(1, LAYERS + 1):
        acc = 0.0
        for (ids, p), (other, logits) in zip(ref, read(root / f"dev.{i}"), strict=True):
            if not np.array_equal(ids, other):
                raise ValueError("different input")
            acc += (np.exp(p) * (p - log_probs(logits))).sum()
        kl.append(float(acc / tokens))
    if not np.isfinite(kl).all() or min(kl) <= 0:
        raise ValueError("invalid intervention")
    return np.array(kl)


def allocate(scores, kl, blocks=2):
    # Extrapolate each layer's measured cost using cumulative contribution.
    ordered = np.sort(scores, axis=1)
    increments = ordered[:, :blocks*512].reshape(LAYERS, 2*blocks, 256).sum(axis=2)
    prices = increments * (kl / increments[:, :2].sum(axis=1))[:, None]
    picks = np.argsort(prices.ravel(), kind="stable")[:blocks * LAYERS]
    return np.bincount(picks // (2*blocks), minlength=LAYERS)


def prepare(folder, atlas):
    kl = screen_kl(folder)
    orig = np.load(atlas)["scores"]
    mean, energy, n = moments(folder / "hidden")
    energy.tofile(folder / "expanded.bin")
    mean.tofile(folder / "mean.bin")
    norm2 = orig / np.fromfile(folder.parent / "energy.bin", "<f8").reshape(orig.shape)
    scores = norm2 * energy
    budget = allocate(scores, kl)
    uniform = np.full(LAYERS, 2)
    variants = [np.ones_like(orig, dtype=np.uint8), keep_mask(orig, uniform),
                keep_mask(scores, uniform), keep_mask(scores, budget)]
    np.stack(variants).tofile(folder / "plans")
    stat = dict(tokens=n, kl=kl.tolist(), blocks=budget.tolist(),
                changed_per_layer=(np.sum(variants[1] != variants[2], axis=1)//2).tolist())
    (folder / "sensitivity.json").write_text(json.dumps(stat, indent=2))
    print("KL order", np.argsort(kl), "budget", budget, flush=True)


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
