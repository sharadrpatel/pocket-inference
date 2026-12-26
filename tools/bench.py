"""Measure what each optimization is worth, adding them one at a time.

    python tools/bench.py models/smollm2 --threads 8

Expects <prefix>.f32.pkt, <prefix>.q8.pkt and <prefix>.q4.pkt from tools/convert.py.
Writes bench.json and prints a Markdown table.
"""
import argparse
import json
import os
import platform
import subprocess

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("prefix")
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--text", default="data/shakespeare.txt")
args = ap.parse_args()


def pocket(command, dtype, *flags):
    cmd = ["build/pocket", command, f"{args.prefix}.{dtype}.pkt", *map(str, flags)]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


T = args.threads
steps = [
    ("Plain C++, no cache", "f32", ["--no-kv", "--no-simd", "--threads", 1]),
    ("+ KV cache", "f32", ["--no-simd", "--threads", 1]),
    ("+ vector instructions", "f32", ["--threads", 1]),
    (f"+ {T} threads", "f32", ["--threads", T]),
    ("+ 8-bit weights", "q8", ["--threads", T]),
    ("+ 4-bit weights", "q4", ["--threads", T]),
]
quality = {d: pocket("perplexity", d, "--file", args.text, "--tokens", 1000, "--threads", T) for d in ("f32", "q8", "q4")}
rows = []
for name, dtype, flags in steps:
    slow = "--no-kv" in flags  # already takes minutes, so run it once
    runs = [pocket("bench", dtype, "--tokens", args.tokens, *flags) for _ in range(1 if slow else args.repeats)]
    best = max(runs, key=lambda r: r["tokens_per_s"])
    rows.append({"step": name, "dtype": dtype, **best, "perplexity": quality[dtype]["perplexity"]})

print(f"{args.tokens} tokens generated on {platform.machine()}, vector code: {rows[-1]['simd']}\n")
print("| Step | Tokens/s | vs previous | vs start | File | Perplexity |\n|---|---:|---:|---:|---:|---:|")
for i, r in enumerate(rows):
    prev = "" if i == 0 else f"{r['tokens_per_s'] / rows[i - 1]['tokens_per_s']:.1f}x"
    print(f"| {r['step']} | {r['tokens_per_s']:.1f} | {prev} | {r['tokens_per_s'] / rows[0]['tokens_per_s']:.0f}x "
          f"| {r['file_mb']:.0f} MB | {r['perplexity']:.2f} |")
with open("bench.json", "w") as f:
    json.dump(rows, f, indent=2)
