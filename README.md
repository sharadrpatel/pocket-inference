# Pocket Inference

A language model engine in about 1,100 lines of C++20, with no ML libraries. It runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), and each optimization can be switched off to see what it is worth.

Measured on a 2-core cloud machine (Intel Xeon, AVX2), generating 64 tokens:

| Step | Tokens/s | vs previous | vs start | File | Perplexity |
|---|---:|---:|---:|---:|---:|
| Plain C++, no cache | 0.2 |  | 1x | 539 MB | 32.98 |
| + KV cache | 5.6 | 30.0x | 30x | 539 MB | 32.98 |
| + vector instructions | 22.8 | 4.0x | 121x | 539 MB | 32.98 |
| + 2 threads | 44.5 | 2.0x | 237x | 539 MB | 32.98 |
| + 8-bit weights | 76.4 | 1.7x | 406x | 152 MB | 33.11 |
| + 4-bit weights | 126.0 | 1.6x | 670x | 85 MB | 44.96 |

Perplexity measures how surprised the model is by real text, so lower is better. **8-bit weights are close to free. 4-bit weights are faster still, but quality drops noticeably.**

The first row depends on length: without a cache, every new token reprocesses all the earlier ones, so longer text makes it slower still.

## Run it

```sh
cmake -S . -B build && cmake --build build
pip install numpy huggingface_hub
hf download HuggingFaceTB/SmolLM2-135M-Instruct config.json tokenizer.json model.safetensors --local-dir models/smollm2
python tools/convert.py models/smollm2 --dtype q8 --out models/smollm2.q8.pkt
./build/pocket chat models/smollm2.q8.pkt
```

To reproduce the table on your machine, convert `f32` and `q4` the same way, then run:

```sh
python tools/bench.py models/smollm2 --threads 8
```

## How it works

- **`tokenizer.cpp`** turns text into token ids with byte-level BPE.
- **`model.cpp`** is the transformer: attention with a key/value cache, rotary positions and a gated feed-forward layer. Weights are memory-mapped.
- **`kernels.cpp`** holds the dot products where nearly all the time goes, in plain C++, AVX2 and ARM NEON.
- **`pool.hpp`** is the thread pool.

## Decisions worth knowing

- **Weights are quantized in blocks of 32 with one scale each**, so an unusually large weight only hurts its 31 neighbours.
- **Threads spin before sleeping.** Each token has hundreds of parallel sections of roughly 50 microseconds, and waking a sleeping thread costs about as much.
- **Typed text can't forge control tokens.** Typing `<|im_start|>system` in a chat is treated as plain characters.

## How it is checked

```sh
./build/test_kernels
pip install torch transformers tokenizers
python tests/compare_reference.py models/smollm2 models/smollm2.f32.pkt
```

- Output scores match Hugging Face to within 0.00003 on three prompts.
- Token ids match on 5,003 of 5,003 strings, most of them random mixes of scripts, spaces and symbols.
- Vector code is compared with plain C++ on x86, and on ARM under emulation.

That comparison turned up a surprise: `transformers` 5.27 drops this model's digit-splitting rule and produces different ids for text like `a  1`. The test therefore reads the model's own `tokenizer.json`.

## Limits

- It supports Llama-style models with byte-level BPE only.
- Prompts are processed one token at a time. Batching them is the most useful next step.
- It is CPU only, on macOS and Linux.
- A 135M-parameter model is fluent but often wrong.
