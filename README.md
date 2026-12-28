# Qwen4-35B-A3B on one Radeon AI PRO R9700

**The goal: run many coding agents in parallel on one 32 GB card.** This C++/HIP inference engine serves Qwen4-35B-A3B to 16 agents at once, each with 184K tokens of context. All experts and all 16 conversations stay in VRAM, so agents don't wait for memory to be reloaded. Speed is tuned for what agents do all day: short turns on long conversations.

**Model files:** [Qwen4-35B-A3B-FITQ2-3bpw-ninfer-R9700](https://huggingface.co/aptp/Qwen4-35B-A3B-FITQ2-3bpw-ninfer-R9700) on Hugging Face, 37 GB.

OpenAI- and Anthropic-compatible HTTP API, text only.

Based on [jmander11/ninfer-amd-r9700](https://github.com/jmander11/ninfer-amd-r9700), the AMD port of [Neroued/NInfer](https://github.com/Neroued/ninfer). Apache-2.0.

## Results

Measured in December 2026 on one R9700 at a 210 W power cap. Test machine: Core i7-1360P with turbo boost disabled, 64 GB of DDR4-3200, the card in an OCuLink dock (PCIe 4.0 x4).

**Decode**, sampled replies on recorded coding-agent turns, reading time not included:

| Requests at once | Per request | All together |
|---:|---:|---:|
| 1 | 247 tok/s | 247 tok/s |
| 2 | 201 tok/s | 403 tok/s |
| 4 | 150 tok/s | 598 tok/s |
| 8 | 110 tok/s | 879 tok/s |
| 12 | 89 tok/s | 1,067 tok/s |
| 16 | 78 tok/s | 1,248 tok/s |

**12 or 16 agents?** On 48 long agent tasks with real tool use, 16 agents together generated 8% more tokens per second than 12, but each one ran 1.2 times slower. Use 16 for the most work done, 12 or fewer when each agent should answer faster.

**Agent turns**, a tool result appended to a cached 72K-token conversation, one request at a time:

| New tokens | Time to first token |
|---:|---:|
| 94 | 53 ms |
| 244 | 82 ms |
| 544 | 120 ms |
| 1,044 | 187 ms |

A cold 64K prompt takes 8.8 s, about 7,300 tok/s.

**Quality** matches 8 bits: on the same source code and documentation the 3-bit weights score a mean NLL of 0.699, the 8-bit GGUF in llama.cpp 0.700.

How far the probabilities move from the 8-bit GGUF (with the 16-bit n-gram table), on the same files, measured with the settings under [Run](#run), context cache compression included:

| KL divergence per token | |
|---|---:|
| Mean | 0.033 |
| **Median** | **0.0009** |
| 90% of tokens below | 0.094 |
| 99% of tokens below | 0.40 |
| Same most likely token | 95.5% |
| Same, where the 8-bit model is over 90% sure (71% of tokens) | 99.95% |

**Why 3 bits.** Not to squeeze the model in at any cost: more bits bought nothing. On 1.13M tokens, experts at 3.25, 3.6 and 4 bits score within 0.001 NLL of the 3-bit mix. What matters is which experts get the bits: 3 bits spread evenly score worse than the mix. Fewer bits are also less to read: a round is 2 to 4% faster than with 3.6-bit experts. The saved memory goes to context.

## What makes it fit and run fast

- **3-bit experts.** FITQ 2.0 at 1.75 to 4.5 bits an expert, 3.0 on average; experts that matter more for code and agent work get more bits. Attention, GDN and the output head use 4.5 to 6 bits. The matrix kernels decode the weights as they multiply.
- **MTP drafts.** The model's draft layer, fine-tuned on coding-agent sessions, proposes four tokens and the model verifies them in one step. That yields about 3.5 tokens a round. A 2-bit copy of the output head makes the proposals.
- **Compact cache.** 4-bit keys and 3-bit values (TQ-K4-V3), 16-bit index keys and recurrent state, and prefix checkpoints in host memory.
- **Only new text is read.** A turn continues from the newest reply. On recorded agent sessions 0.1% of prompt tokens were read twice.

Each of these was measured before it was kept. [Kernel experiments](docs/maintainer/qwen4-kernel-experiments.md) lists the numbers, failed attempts included.

## Context memory

**One shared pool in VRAM: 2,949,120 tokens.** Requests take pages from it as they grow, so it is not divided into fixed shares. It covers 16 conversations at the full 184K. With fewer or shorter ones, a single conversation can go further: raise `--max-context`, up to 1,048,576 tokens.

**More context per agent.** The system RAM tier increases the maximum context per agent. Example for a host with 64 GB of RAM: 16 agents with up to 512K tokens each instead of 184K.

```sh
  --max-context 524288 --kv-ram-capacity 36096 --kv-idle-timeout 0
```

All 16 agents decode in parallel until their total context no longer fits into the shared cache in VRAM, 2.9M tokens. As the contexts grow further, some agents wait in the RAM tier and take turns with the others.

Linux lets the GPU driver use half of the RAM by default, which is too little for this example. Raise the limit to 40 GiB with the kernel parameter `ttm.pages_limit=10485760`.

`--kv-disk-capacity` with `--kv-disk-location` adds an SSD tier behind it, which keeps conversations across restarts.

## Requirements

- Radeon AI PRO R9700 (`gfx1201`)
- Linux with the `amdgpu` driver; tested on Ubuntu 26.04, whose kernel already has it
- ROCm 10.1
- Host RAM:
  - 3 GB for the engine, measured with all 16 conversations at 175K tokens
  - 20 GB for the n-gram table (Engram), recommended: the speeds above need it. Without `--ngram-ram-capacity` the table is read from the SSD, which is slower.
  - System RAM tier (optional): more context per agent, see [Context memory](#context-memory)

## Build

ROCm 10.1, from AMD's repository for Ubuntu 26.04:

```sh
curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg | sudo gpg --dearmor -o /etc/apt/keyrings/amdrocm.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/ stable main" \
  | sudo tee /etc/apt/sources.list.d/amdrocm.list
sudo apt update
sudo apt install amdrocm-runtime-dev10.1 amdrocm-profiler-base10.1 amdrocm-ccl-dev10.1
sudo usermod -aG render,video $USER   # GPU access; log in again afterwards
```

The engine:

```sh
sudo apt install build-essential cmake ninja-build git patch pkg-config python3 curl \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libcurl4-openssl-dev libzstd-dev

git clone https://github.com/a-ptp/ninfer-amd-r9700.git
cd ninfer-amd-r9700
ROCM=/opt/rocm/core-10.1
cmake -S . -B build-r9700 -G Ninja -DCMAKE_BUILD_TYPE=Release -DNINFER_BUILD_APPS=ON \
  -DCMAKE_PREFIX_PATH=$ROCM -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang
cmake --build build-r9700 --parallel 8 --target ninfer ninfer-serve
```

## Model files

Download them from [Hugging Face](https://huggingface.co/aptp/Qwen4-35B-A3B-FITQ2-3bpw-ninfer-R9700), 37 GB:

```sh
MODEL=$HOME/models/qwen4-3bpw
hf download aptp/Qwen4-35B-A3B-FITQ2-3bpw-ninfer-R9700 --local-dir $MODEL
```

| File | Contents |
|---|---|
| `qwen4-35b-a3b.ninfer` | tokenizer, embedding, shared experts, hyper-connections, fine-tuned MTP layer |
| `fitq.records`, `fitq.side` | 3-bit experts |
| `fitq.mtp.records`, `fitq.mtp.side` | 3-bit experts of the MTP layer |
| `fitq.dense` | attention, GDN and output head |
| `ngram_table.int8.bin` | n-gram table |

## Run

```sh
NINFER_FITQ_EXPERTS=$MODEL/fitq build-r9700/apps/ninfer-serve $MODEL/qwen4-35b-a3b.ninfer \
  --ngram-table $MODEL/ngram_table.int8.bin --ngram-ram-capacity 19865 \
  --host 127.0.0.1 --port 8080 \
  --max-concurrency 16 --max-context 184320 \
  --spec mtp --draft-tokens 4 --draft-head q2 \
  --kv-cache tq-k4-v3 --gdn-state bf16 \
  --prefill-chunk 8192 --expert-prefill-activation a8 --prefill-block-score bf16 \
  --no-p-less-sampling --temperature 1.0 --top-p 0.95 --top-k 20
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
```

For one prompt without a server, use `build-r9700/apps/ninfer` with `--prompt`.

## Limits

- One R9700, text only.
- Prompts of several requests are read one after another.

## Documentation

- [Serving](docs/serving.md): HTTP API, tools, structured output, caching, metrics
- [Command line](docs/cli.md#qwen4-startup-options): every Qwen4 option
- [FITQ 2.0 weights](docs/maintainer/qwen4-fitq2-experts.md): formats, kernels, measurements
- [Model](docs/maintainer/qwen4-35b-a3b-model.md): architecture and execution
- [All documentation](docs/README.md)
- [Credits and licenses](docs/acknowledgements.md)
