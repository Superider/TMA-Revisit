"""Offline, uniform-width FFN reduction for dense Granite 3.3 2B Q4_K_M."""
import argparse
import ctypes as C
from pathlib import Path
import gguf
import numpy as np

WIDTH, DIM, LAYERS = 8192, 2048, 40
FF = "granite.feed_forward_length"
ROLES = ("gate", "up", "down")


def select(scores, blocks, method):
    if not 1 <= blocks < WIDTH // 256:
        raise ValueError("drop 1 to 31 blocks")
    if method == "blocks":
        scores = scores.reshape(-1, 256).sum(axis=1)
    n = blocks if method == "blocks" else blocks * 256
    keep = np.ones(scores.size, dtype=bool)
    keep[np.argsort(scores, kind="stable")[:n]] = False
    return np.flatnonzero(keep.repeat(256) if method == "blocks" else keep)


def name(i, role):
    return f"blk.{i}.ffn_{role}.weight"


def validate(reader):
    ts = {t.name: t for t in reader.tensors}
    if (reader.get_field("general.architecture").contents() != "granite"
            or reader.get_field(FF).contents() != WIDTH or len(ts) != 362
            or reader.get_field("granite.block_count").contents() != LAYERS
            or reader.endianess != gguf.GGUFEndian.LITTLE):
        raise ValueError("expected a single dense Granite 3.3 2B GGUF")
    for i in range(LAYERS):
        for role in ROLES:
            t = ts[name(i, role)]
            shape = (WIDTH, DIM) if role == "down" else (DIM, WIDTH)
            if tuple(t.shape) != shape or t.tensor_type.name not in ("Q4_K", "Q6_K"):
                raise ValueError(t.name)
    return ts


def open_writer(reader, path, width, bias=False):
    varying = isinstance(width, list)
    writer = gguf.GGUFWriter(path, "granite")
    for key, f in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key == FF and varying:
            writer.add_key_value(key, width, gguf.GGUFValueType.ARRAY,
                                 sub_type=gguf.GGUFValueType.UINT32)
            continue
        value = width if key == FF else f.contents()
        if key == "general.name":
            value += " TMA adaptive FFN" if varying else f" TMA FFN {width}"
            if bias:
                value += " mean correction"
        writer.add_key_value(key, value, f.types[0],
                             sub_type=f.types[-1] if len(f.types) > 1 else None)
    for t in reader.tensors:
        rows, cols = t.data.shape if t.data.ndim == 2 else (0, 0)
        shape = t.data.shape
        w = width[int(t.name.split(".")[1])] if varying and t.name.startswith("blk.") else width
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight")):
            shape = (w, cols)
        if t.name.endswith(".ffn_down.weight"):
            shape = (rows, cols * w // WIDTH)
        writer.add_tensor_info(t.name, shape, t.data.dtype,
                               int(np.prod(shape)) * t.data.itemsize, t.tensor_type)
    if bias:
        for i in range(LAYERS):
            writer.add_tensor_info(f"blk.{i}.ffn_down.bias", (DIM,), np.dtype("float32"), DIM*4)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    return writer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("energy", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--drop", required=True, type=int)
    p.add_argument("--method", choices=["channels", "blocks", "repack"], default="channels")
    p.add_argument("--library", type=Path)
    args = p.parse_args()
    energy = np.fromfile(args.energy, dtype="<f8").reshape(LAYERS, WIDTH)
    if not np.isfinite(energy).all() or (energy < 0).any() or (energy.sum(axis=1) == 0).any():
        raise ValueError("invalid energy")
    if args.method != "blocks":
        if not args.library:
            p.error("--library is required for channel repacking")
        pack = C.CDLL(str(args.library.resolve())).pack
        pack.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int]
        pack.restype = C.c_int
    reader = gguf.GGUFReader(args.source)
    ts = validate(reader)
    width = WIDTH - args.drop * 256
    if (args.drop != 0 if args.method == "repack" else not 0 < width < WIDTH):
        p.error("invalid width")
    tmp = args.output.with_suffix(".partial")
    atlas = args.output.with_suffix(".npz")
    if any(f.exists() for f in (tmp, atlas, args.output)):
        raise FileExistsError("choose a fresh output name")
    scores = np.empty_like(energy)
    indices = np.empty((LAYERS, width), dtype=np.int32)
    writer = open_writer(reader, tmp, width)
    current = -1
    for t in reader.tensors:
        data = t.data
        if t.name.endswith(tuple(f".ffn_{r}.weight" for r in ROLES)):
            i = int(t.name.split(".")[1])
            if current != i:
                current = i
                down = ts[name(i, "down")]
                d = gguf.dequantize(down.data, down.tensor_type)
                scores[i] = energy[i] * np.einsum("ij,ij->j", d, d, dtype=np.float64)
                if not np.isfinite(scores[i]).all():
                    raise ValueError("nonfinite weights")
                keep = (np.arange(WIDTH) if args.method == "repack"
                        else select(scores[i], args.drop, args.method))
                indices[i] = keep
                print("layer", i, flush=True)
            if t.name.endswith(".ffn_down.weight"):
                if args.method == "blocks":
                    raw = data.reshape(DIM, WIDTH // 256, -1)
                    data = np.ascontiguousarray(raw[:, keep[::256] // 256]).reshape(DIM, -1)
                else:
                    reduced = np.ascontiguousarray(d[:, keep], dtype=np.float32)
                    data = np.empty((DIM, data.shape[1] * width // WIDTH), np.uint8)
                    if pack(int(t.tensor_type), reduced.ctypes.data, data.ctypes.data, DIM, width):
                        raise ValueError("quantizer rejected input")
            else:
                data = data[keep]
        writer.write_tensor_data(data)
    writer.close()
    check = gguf.GGUFReader(tmp)
    if check.get_field(FF).contents() != width or len(check.tensors) != len(ts):
        raise ValueError("bad output directory")
    for t in check.tensors:
        original = ts[t.name]
        if t.tensor_type != original.tensor_type:
            raise ValueError(t.name)
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight")):
            expected = original.data[indices[int(t.name.split(".")[1])]]
        elif t.name.endswith(".ffn_down.weight"):
            if tuple(t.shape) != (width, DIM):
                raise ValueError(t.name)
            continue
        else:
            expected = original.data
        if not np.array_equal(t.data, expected):
            raise ValueError(t.name)
    del check, t
    tmp.rename(args.output)
    np.savez(atlas, scores=scores, indices=indices)
    print(width, args.output.stat().st_size)


if __name__ == "__main__":
    main()
