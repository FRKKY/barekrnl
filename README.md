# barekrnl

An LLM inference engine in Rust with HIP kernels for AMD Strix Halo (`gfx1151`).

Version 2 is being built around NemoChonk-Nano-95B-A7B, with Muse Glimmer 1.5
next. **The version 2 code has not run on a GPU yet.** Its CPU tests pass and its
kernels compile. No speed or accuracy is claimed until it is measured.

## Layout

| Crate | What it does |
| --- | --- |
| `crates/nemochonk` | The NemoChonk engine, its kernels, tokenizer and chat template |
| `crates/serve` | OpenAI chat API, request scheduler and prompt state cache |
| `crates/score` | Times any OpenAI-compatible server the same way |
| `crates/hip`, `mem`, `kernel-build` | HIP runtime layer, session memory, kernel build |
| `crates/formats`, `gguf`, `json` | Model file and JSON readers |
| `crates/amd`, `bin`, `core`, `decode` | Version 1, for Qwen4 ([milestones](docs/qwen4/MILESTONES.md), [roadmap](docs/qwen4/ROADMAP.md)) |

## Build

Needs Rust 1.98 or later and ROCm 10.1. `scripts/fetch-rocm.py` unpacks a pinned,
checksum-verified ROCm without installing it; [CI](.github/workflows/ci.yml) shows
the package list. No GPU is needed to build or to run the CPU tests.

```bash
export ROCM_PATH=/opt/rocm
cargo build --release -p barekrnl-nemochonk -p barekrnl-serve -p barekrnl-score
cargo test --lib --bins --workspace
```

## Serve NemoChonk

Download `UD-Q4_K_XL` and the Q8_0 MTP file from
[Unsloth's GGUF repository](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
The model has its own license.

```bash
N=NemoChonk-Nano-95B-A7B-Preview
./target/release/barekrnl-serve \
  --model $N-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp mtp-$N-Q8_0.gguf \
  --listen 127.0.0.1:18088
```

The server has no authentication: keep it on a trusted address. It streams
reasoning, answers and tool calls, and can hold a reply to a JSON schema or to a
tool call. Stop strings, log probabilities, images and `tool_choice: none` are
refused for now.

## Check and measure

| Program | What it checks |
| --- | --- |
| `nemochonk check` | The same tokens with and without drafts, alone and in a batch, and after restoring a saved session |
| `nemochonk bench` | Prompt reading and writing speed of the engine itself |
| `accuracy` | Distance to the original model on [strix-benchmarks](https://github.com/JohannesBertens/strix-benchmarks)' reference rows |
| `barekrnl-score` | Speed of a running server, one prompt at a time and all together |
| `barekrnl-replay` | Request times of a running server under the shape of recorded traffic, with filler text |

## Credits and license

Apache-2.0. The NemoChonk engine comes from
[rusty-gufo](https://github.com/mduka/rusty-gufo) and its kernels from
[Gufo](https://github.com/gufo-org/gufo). See [NOTICE](NOTICE) and `licenses/`.
