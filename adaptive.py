"""Materialize calibrated FFN widths, optionally with mean output correction."""
import argparse
import ctypes as C
from pathlib import Path
import json

import gguf
import numpy as np

from reduce import DIM, FF, LAYERS, WIDTH, name, open_writer, validate
from phase2 import allocate, keep_mask


def export(source, folder, scores, blocks, output, library, correct=False):
    mean = np.fromfile(folder / "mean.bin", "<f8").reshape(LAYERS, WIDTH)
    mask = keep_mask(scores, blocks)
    widths = mask.sum(axis=1).astype(int).tolist()
    reader = gguf.GGUFReader(source)
    tensors = validate(reader)
    meta = widths if len(set(widths)) > 1 else widths[0]
    temp = output.with_suffix(".partial")
    if output.exists() or temp.exists():
        raise FileExistsError(output)
    quant = C.CDLL(str(library.resolve())).pack
    quant.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int]
    quant.restype = C.c_int
    writer = open_writer(reader, temp, meta, correct)
    bias = np.zeros((LAYERS, DIM), np.float32)
    for t in reader.tensors:
        data = t.data
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight")):
            i = int(t.name.split(".")[1])
            w = widths[i]
            keep = np.flatnonzero(mask[i])
            if w != WIDTH and t.name == name(i, "down"):
                d = gguf.dequantize(data, t.tensor_type)
                small = np.ascontiguousarray(d[:, keep])
                data = np.empty((DIM, data.shape[1] * w // WIDTH), np.uint8)
                if quant(int(t.tensor_type), small.ctypes.data, data.ctypes.data, DIM, w):
                    raise ValueError(t.name)
                if correct:
                    new = gguf.dequantize(data, t.tensor_type)
                    bias[i] = d @ mean[i] - new @ mean[i, keep]
                print(i, w, flush=True)
            elif w != WIDTH:
                data = data[keep]
        writer.write_tensor_data(data)
    if correct:
        if not np.isfinite(bias).all():
            raise ValueError("bad correction")
        for b in bias:
            writer.write_tensor_data(b)
    writer.close()
    check = gguf.GGUFReader(temp)
    if check.get_field(FF).contents() != meta or len(check.tensors) != len(tensors) + correct * LAYERS:
        raise ValueError("bad metadata")
    for t in check.tensors:
        if t.name.endswith(".ffn_down.bias"):
            expected = bias[int(t.name.split(".")[1])]
        else:
            expected = tensors[t.name].data
            if tensors[t.name].tensor_type != t.tensor_type:
                raise ValueError(t.name)
            if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight")):
                expected = expected[mask[int(t.name.split(".")[1])].astype(bool)]
            if t.name.endswith(".ffn_down.weight"):
                w = widths[int(t.name.split(".")[1])]
                if tuple(t.shape) != (w, DIM):
                    raise ValueError(t.name)
                if w != WIDTH:
                    continue
        if not np.array_equal(t.data, expected):
            raise ValueError(t.name)
    del check, t
    temp.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--blocks", type=int, default=2, choices=range(1, 16))
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--correct", action="store_true")
    args = p.parse_args()
    scores = np.load(args.folder / "e2.npz")["scores"]
    kl = np.array(json.loads((args.folder / "sensitivity.json").read_text())["kl"])
    blocks = (np.full(LAYERS, args.blocks) if args.uniform
              else allocate(scores, kl, args.blocks))
    export(args.source, args.folder, scores, blocks, args.output, args.library, args.correct)
