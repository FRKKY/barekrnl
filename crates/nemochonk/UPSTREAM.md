# NemoChonk Nano upstream

The crate ports Gufo v0.44.0's `src/models/nemochonk_nano` (`6162ae2b`). Gufo added the model in #2176
(`288e8b3e`) and changed it in #2234, #2235, #2236, #2240, #2242, #2243,
#2244, #2246 and #2248; the port starts from the state after them.

The kernels in `hip/` have since moved to Gufo v0.45.0 (include paths changed,
nothing else), and `src/engine/step.rs` keeps a verification's rows in a log as
that version does, runs a step's routed experts on a second stream beside the
mixer, and prefetches weights in passes of up to 4 rows. The rest of the host code still follows v0.44.0. The serving
runner, prompt cache, image host code and tool calls are not imported, so rows
below that name them describe rusty-gufo, not this repository.

## Device code

- `hip/` (`nemochonk_kernels`, `nemochonk_prefill`, `nemochonk_sparse_gemv`,
  `nemochonk_draft_head`, `nemochonk_head_screen`, `.hip` and `.hpp`): Gufo
  v0.44.0's files byte for byte.
- `vision/nemochonk_vision_encoder.hip`: the kernels of Gufo's file, unchanged;
  its host part is `src/vision/`. `vision/nemochonk_vision_image.hpp`: byte for
  byte.
- `kernels/`: the crate that compiles them. `adapters*.hip` hold the entries
  that take C++ types or launch several kernels at once, `launch.toml` the
  launchers with the buffer extents they check.

## Host code

Everything under `src/` is Rust; each file names the C++ file it ports.

| Rust | Gufo |
| --- | --- |
| `src/config.rs` | `nemochonk_config.{hpp,cpp}` |
| `src/weights.rs` | `nemochonk_weights.{hpp,cpp}` |
| `src/probe.rs` | `nemochonk_probe.{hpp,cpp}` |
| `src/gguf_files.rs` | `core::GgufReader::OpenFile`, which opens a whole split set |
| `src/device_weights.rs` | `nemochonk_engine.cpp`: `WeightLoader`, `LoadBlock`, `CheckMoeFold` |
| `src/state_layout.rs` | `nemochonk_engine.cpp`: `DeclareState`, `NewSession`, `BackRows` |
| `src/engine/mod.rs` | `nemochonk_engine.{hpp,cpp}`: `Engine::Load`, `Session` |
| `src/engine/scratch.rs`, `ops.rs` | `nemochonk_engine.cpp`: `Scratch`, `WideFits`, `Mm` |
| `src/engine/block.rs` | `nemochonk_engine.cpp`: `Block`, `MqaStoreKv`, `MqaMixer`, `Head` |
| `src/engine/prefill.rs` | `nemochonk_engine.cpp`: `Prefill`, `PrefillThrough`, `PrefillRows`, `Pass` |
| `src/engine/step.rs` | `nemochonk_engine.cpp`: `Decode`, `DecodeBatch`, `Verify`, `VerifyBatch`, `Accept`, `AcceptTree`, `Rollback` |
| `src/engine/mtp.rs` | `nemochonk_engine.cpp`: `MtpRows`, `MtpFollow`, `LaneFollow`, `MtpDraft`, `MtpDraftGreedy`, `MtpDraftTop` |
| `src/runner/mod.rs` | `nemochonk_runner.{hpp,cpp}`: the factory, `Descriptor`, `ResourceClaim`, `DecodeStep`, `DecodeBatch` |
| `src/runner/state.rs` | `nemochonk_runner.cpp`: `NemoChonkState`, `Prefill`, selection |
| `src/runner/prompt.rs` | `nemochonk_runner.cpp`: `PreparePrompt`, `TokenPiece`, stop tokens |
| `src/runner/speculative.rs` | `nemochonk_speculative.{hpp,cpp}` |
| `src/runner/continuation.rs` | `nemochonk_cache_adapter.{hpp,cpp}`, `nemochonk_state_layout.{hpp,cpp}`, `BuildIdentity` |
| `src/runner/images.rs` | `nemochonk_runner.cpp`: `NemoChonkPromptContext`, `EnsureRows`, `ImageInputRows` |
| `src/vision/cache.rs` | `vision/nemochonk_vision_cache.hpp` |
| `src/vision/encoder.rs` | `vision/nemochonk_vision_encoder.hip`: `Upload`, `Encode` |
| `src/vision/image.rs` | `vision/nemochonk_vision_image.{hpp,cpp}` |
| `src/vision/projector.rs` | `vision/nemochonk_vision_encoder.hip`: `Open` |
| `src/text/chat_template.rs` | `text/nemochonk_chat_template.{hpp,cpp}` |
| `src/text/gguf_meta.rs` | `text/nemochonk_gguf_meta.{hpp,cpp}` |
| `src/text/gufo_adapter.rs` | `text/nemochonk_gufo_adapter.{hpp,cpp}` |
| `src/text/json.rs` | `text/nemochonk_json.{hpp,cpp}` |
| `src/text/pretokenizer.rs` | `text/nemochonk_pretokenizer.{hpp,cpp}` |
| `src/text/tokenizer.rs` | `text/nemochonk_tokenizer.{hpp,cpp}` |
| `src/text/tool_dialect.rs` | `text/nemochonk_tool_dialect.{hpp,cpp}` |
| `src/text/unicode.rs`, `unicode_tables.rs` | `text/nemochonk_unicode.{hpp,cpp}`, `nemochonk_unicode_tables.cpp` |
| `models.json`, `models.lock.json` | `extension.json` (name, version, models), `models.lock.json` |

`unicode_tables.rs` is generated from the C++ table, range for range.

Where the port differs in form, with the same output:

- C++ refuses a GGUF tensor without data; the shared GGUF parser refuses one
  before the weights see it.
- `json.rs` writes only `json.dumps`' default spelling, the one the chat
  template uses; C++'s other separators and float styles have no caller.
- gufo-core's tool call has no `partial_arguments`, which only C++'s
  generation parser sets.
- One prompt pass runs at a time, and a second one is refused while it is
  paused between layer groups; C++ calls its host back inside the pass.
- A decode of one session and a verification of one take the batched path;
  a session's rows have the same bytes there.
- The prompt passes' wide row set exists only where memory is
  demand-mapped; without that C++ allocates it whole. Its key selections are
  allocated when the set is mapped.
- The snapshots of a verification are made for as many sessions as verify
  together, not for eight, and the MTP block keeps its input and residual in
  the trunk's update buffers instead of two of its own.
- The encoder's matrix products name no hipBLASLt kernel: like C++ they take
  the first of its heuristic's, without a workspace, and hipBLAS where it has
  none.
