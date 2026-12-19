"""Prepare Phase 2 from a completed Phase 1 run, then evaluate the physical GGUFs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from measure2 import HERE, invoke
from phase2 import prepare, screen_masks


def build(root, model, probe, library, device):
    folder = root / "p2"
    folder.mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(device))
    screen_masks(np.load(root / "c2.npz")["indices"]).tofile(folder / "screens")
    invoke(probe, model, "logits", HERE / "sensitivity.txt", folder / "dev", device,
           [folder / "screens"])
    data = [(HERE / f).read_text().strip() for f in ("calibration.txt", "extra.txt")]
    (folder / "train.txt").write_text("\n".join(data) + "\n", encoding="ascii")
    invoke(probe, model, "trace", folder / "train.txt", folder / "hidden", device)
    prepare(folder, root / "c2.npz")
    invoke(probe, model, "logits", HERE / "evaluation.txt", folder / "masked", device,
           [folder / "plans"])
    subprocess.run([sys.executable, HERE / "reduce.py", model, folder / "expanded.bin",
                    folder / "e2.gguf", "--drop", "2", "--library", library], env=env, check=True)
    for tag, args in [("a2", []), ("ac2", ["--correct"]), ("a6", ["--blocks", "6"]),
                      ("e6", ["--uniform", "--blocks", "6"])]:
        subprocess.run([sys.executable, HERE / "adaptive.py", model, folder, library,
                        folder / (tag + ".gguf"), *args], env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Phase 1 run directory")
    p.add_argument("model", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--device", type=int, required=True)
    args = p.parse_args()
    build(args.root, args.model, args.probe, args.library, args.device)
