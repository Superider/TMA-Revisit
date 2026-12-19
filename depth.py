"""Estimate marginal cost at multiple widths on the Phase 2 development corpus."""
import argparse
import json
from pathlib import Path

import numpy as np
from adaptive import export
from measure2 import HERE, invoke
from phase2 import keep_mask, screen_kl
from reduce import LAYERS, WIDTH

DEPTHS = (2, 6, 10)


def screen(scores, depth):
    keep = keep_mask(scores, [depth]*LAYERS)
    masks = np.ones((LAYERS+1, LAYERS, WIDTH), dtype=np.uint8)
    for i in range(LAYERS):
        masks[i+1, i] = keep[i]
    return masks


def optimize(scores, observed, blocks=5):
    """Interpolate KL versus removed contribution and solve the discrete budget exactly."""
    cap = 2*blocks
    if not 0 < cap <= DEPTHS[-1] or observed.shape != (LAYERS, len(DEPTHS)):
        raise ValueError("unsupported depth")
    if not np.isfinite(observed).all() or np.any(observed < 0):
        raise ValueError("bad KL")
    ranks = np.sort(scores, axis=1)[:, :256*DEPTHS[-1]]
    energy = np.cumsum(ranks.reshape(LAYERS, -1, 256).sum(axis=2), axis=1)
    knots = np.array(DEPTHS)-1
    costs = np.zeros((LAYERS, cap+1))
    for i in range(LAYERS):
        costs[i, 1:] = np.interp(energy[i, :cap], np.r_[0., energy[i, knots]],
                                 np.r_[0., np.maximum.accumulate(observed[i])])
    budget = blocks * LAYERS
    dp = np.full(budget+1, np.inf)
    dp[0] = 0.
    back = np.zeros((LAYERS, budget+1), int)
    for i in range(LAYERS):
        table = np.full((cap+1, budget+1), np.inf)
        for k in range(cap+1):
            table[k, k:] = dp[:budget+1-k] + costs[i, k]
        back[i] = table.argmin(axis=0)
        dp = table.min(axis=0)
    plan = np.zeros(LAYERS, int)
    for i in reversed(range(LAYERS)):
        plan[i] = back[i, budget]
        budget -= plan[i]
    if budget:
        raise ValueError("incomplete allocation")
    return plan


def run(args):
    root = args.root
    folder = root / "p3"
    folder.mkdir(exist_ok=True)
    scores = np.load(root / "p2/e2.npz")["scores"]
    if args.mode == "screen":
        for depth in DEPTHS:
            path = folder / f"depth{depth}"
            path.mkdir()
            screen(scores, depth).tofile(path / "masks")
            invoke(args.probe, args.model, "logits", HERE / "sensitivity.txt",
                   path / "dev", args.device, [path / "masks"])
            print("screened", depth, flush=True)
        return
    if args.mode == "plan":
        obs = np.stack([screen_kl(folder / f"depth{k}") for k in DEPTHS], axis=1)
        plan = optimize(scores, obs)
        (folder / "allocation.json").write_text(json.dumps(dict(
            depths=DEPTHS, kl=obs.tolist(), blocks=plan.tolist()), indent=2))
        return
    plan = np.array(json.loads((folder / "allocation.json").read_text())["blocks"])
    if args.mode == "reconstruct":
        mean = np.fromfile(root / "p2/mean.bin", "<f8").reshape(scores.shape)
        energy = np.fromfile(root / "p2/expanded.bin", "<f8").reshape(scores.shape)
        n = json.loads((root / "p2/sensitivity.json").read_text())["tokens"]
        # After mean compensation the uncorrelated residual cost is proportional to variance.
        scores *= np.clip(1 - n*mean**2/energy, 0, 1)
    tag = "r5" if args.mode == "reconstruct" else "m5"
    export(args.model, root / "p2", scores, plan, folder / (tag + ".gguf"),
           args.library, correct=tag == "r5")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("screen", "plan", "convert", "reconstruct"))
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--device", type=int, required=True)
    run(p.parse_args())
