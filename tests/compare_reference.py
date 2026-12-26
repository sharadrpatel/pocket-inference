"""Check Pocket against Hugging Face: token ids must match exactly and logits closely.

    pip install torch transformers tokenizers
    python tests/compare_reference.py models/smollm2 models/smollm2.f32.pkt
"""
import random
import subprocess
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

hf_dir, pkt = sys.argv[1:3]
POCKET = "build/pocket"
# Read tokenizer.json directly. transformers 5.27 loads this model as a GPT2Tokenizer and
# drops the file's digit-splitting step, so AutoTokenizer gives different ids for "a  1".
tok = Tokenizer.from_file(f"{hf_dir}/tokenizer.json")


def reference_tokens(text):
    return tok.encode(text, add_special_tokens=False).ids


def pocket_tokens(texts):
    escaped = "\n".join(t.replace("\\", "\\\\").replace("\n", "\\n") for t in texts)
    out = subprocess.run([POCKET, "tokenize", pkt], input=(escaped + "\n").encode(), capture_output=True, check=True)
    return [[int(i) for i in line.split()] for line in out.stdout.decode().split("\n")[: len(texts)]]


random.seed(0)
alphabet = list("abcXYZ  \n\t'.,!?-_()\"\\/0123") + ["'s", "'re", "n't", "é", "ß", "漢", "字", "नम", "\u0301", "😀", "½", "\u00a0", "\u3000", "ગુજ", "the ", " and"]
texts = ["".join(random.choices(alphabet, k=random.randint(1, 40))) for _ in range(5000)]
texts += ["Hello, world! It's 2026.", "def f(x):\n    return x + 1\n", "x" * 300]
bad = [(t, a, b) for t, a, b in zip(texts, pocket_tokens(texts), map(reference_tokens, texts)) if a != b]
print(f"tokenizer: {len(texts) - len(bad)}/{len(texts)} random strings match")
for t, a, b in bad[:5]:
    print("  mismatch", repr(t), a, b)

model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32)
worst = 0.0
for prompt in ("The capital of France is", "def fibonacci(n):", "In 1969, the first humans walked on the Moon. " * 8):
    out = subprocess.run([POCKET, "logits", pkt, "--prompt", prompt], capture_output=True, text=True, check=True)
    mine = np.array(out.stdout.split(), dtype=np.float64)
    with torch.no_grad():
        ref = model(torch.tensor([reference_tokens(prompt)])).logits[0, -1].double().numpy()
    worst = max(worst, np.abs(mine - ref).max())
    print(f"logits: max difference {np.abs(mine - ref).max():.5f}, top token {tok.decode([mine.argmax()])!r} vs {tok.decode([ref.argmax()])!r}")

sys.exit(1 if bad or worst > 0.01 else 0)
