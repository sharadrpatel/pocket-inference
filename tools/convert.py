"""Convert a Hugging Face Llama-style model into Pocket's single-file format.

    python tools/convert.py models/smollm2 --dtype q8 --out models/smollm2.q8.pkt

Needs only numpy. The safetensors file is read directly.
"""
import argparse
import json
import struct
import sys
import unicodedata
from pathlib import Path

import numpy as np

DTYPES = {"f32": 0, "q8": 1, "q4": 2}
BLOCK = 32


def open_safetensors(path):
    """Return a function that loads one tensor by name as float32."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)

    def load(name):
        info = header[name]
        data = raw[slice(*info["data_offsets"])]
        if info["dtype"] == "BF16":  # bfloat16 is the top half of a float32
            arr = (data.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            arr = data.view("<f2").astype(np.float32)
        elif info["dtype"] == "F32":
            arr = data.view("<f4")
        else:
            raise SystemExit(f"{name}: unsupported dtype {info['dtype']}")
        return arr.reshape(info["shape"])

    return load


def quantize(w, dtype):
    if dtype == "f32":
        return w.astype("<f4").tobytes()
    if w.shape[1] % BLOCK:
        raise SystemExit(f"row length {w.shape[1]} is not a multiple of {BLOCK}")
    b = w.reshape(-1, BLOCK)
    if dtype == "q8":
        scale = np.abs(b).max(axis=1) / 127
        q = np.rint(b / np.where(scale == 0, 1, scale)[:, None]).astype(np.int8)
        out = np.empty(len(b), dtype=[("scale", "<f4"), ("q", "i1", BLOCK)])
    else:
        # The 4-bit range is lopsided (-8 to 7), so map the largest weight, sign included, to -8.
        peak = b[np.arange(len(b)), np.abs(b).argmax(axis=1)]
        scale = peak / -8
        q = np.rint(b / np.where(scale == 0, 1, scale)[:, None]).clip(-8, 7).astype(np.int8) + 8
        q = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
        out = np.empty(len(b), dtype=[("scale", "<f4"), ("q", "u1", BLOCK // 2)])
    out["scale"], out["q"] = scale, q
    return out.tobytes()


def byte_decoder():
    """Undo GPT-2's trick of writing every byte as a printable character."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in printable}
    extra = (b for b in range(256) if b not in printable)
    table.update({chr(256 + i): b for i, b in enumerate(extra)})
    return table


def unicode_ranges(test):
    ranges, start = [], None
    for c in range(sys.maxunicode + 2):
        hit = c <= sys.maxunicode and test(chr(c))
        if hit and start is None:
            start = c
        elif not hit and start is not None:
            ranges.append((start, c - 1))
            start = None
    return ranges


def tokenizer_bytes(tok, vocab_size):
    vocab = tok["model"]["vocab"]
    special = {t["id"]: t["content"] for t in tok["added_tokens"] if t["special"]}
    decode = byte_decoder()
    pieces = [b""] * vocab_size
    for text, i in vocab.items():
        pieces[i] = text.encode() if i in special else bytes(decode[ch] for ch in text)
    out = bytearray()
    for i, p in enumerate(pieces):
        out += struct.pack("<BH", i in special, len(p)) + p

    merges = [m.split(" ") if isinstance(m, str) else m for m in tok["model"]["merges"]]
    out += struct.pack("<I", len(merges))
    for a, b in merges:
        out += struct.pack("<III", vocab[a], vocab[b], vocab[a + b])

    white_space = {*range(9, 14), 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}
    for test in (
        lambda ch: unicodedata.category(ch)[0] == "L",
        lambda ch: unicodedata.category(ch)[0] == "N",
        lambda ch: ord(ch) in white_space,
    ):
        r = unicode_ranges(test)
        out += struct.pack("<I", len(r)) + b"".join(struct.pack("<II", *x) for x in r)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--dtype", choices=DTYPES, default="q8")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text())
    tok = json.loads((args.model_dir / "tokenizer.json").read_text())
    if cfg["model_type"] != "llama" or cfg.get("rope_scaling") or cfg.get("attention_bias"):
        raise SystemExit("only plain Llama-style models are supported")
    if tok["model"]["type"] != "BPE":
        raise SystemExit("only byte-level BPE tokenizers are supported")
    ids = {t["content"]: t["id"] for t in tok["added_tokens"]}
    tied = cfg.get("tie_word_embeddings", False)
    load = open_safetensors(args.model_dir / "model.safetensors")

    with open(args.out, "wb") as f:
        f.write(b"PKT1")
        f.write(struct.pack(
            "<12I2f", DTYPES[args.dtype], cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"],
            cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"],
            cfg["max_position_embeddings"], ids["<|endoftext|>"], ids["<|im_end|>"], ids["<|im_start|>"], tied,
            cfg["rope_theta"], cfg["rms_norm_eps"]))
        f.write(tokenizer_bytes(tok, cfg["vocab_size"]))

        def put(data):
            f.write(b"\0" * (-f.tell() % 64) + data)

        def vec(name):
            put(load(name).astype("<f4").tobytes())

        def mat(name):
            put(quantize(load(name), args.dtype))

        mat("model.embed_tokens.weight")
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}."
            vec(p + "input_layernorm.weight")
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mat(f"{p}self_attn.{n}.weight")
            vec(p + "post_attention_layernorm.weight")
            for n in ("gate_proj", "up_proj", "down_proj"):
                mat(f"{p}mlp.{n}.weight")
        vec("model.norm.weight")
        if not tied:
            mat("lm_head.weight")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
