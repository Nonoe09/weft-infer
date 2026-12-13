# RFC-006 — GGUF, Agent Protocol and Broader Model Applicability

- **Status**: draft (design only, no implementation in this change)
- **Depends on**: RFC-001 (profiler), RFC-002 (MVP engine), RFC-003 (arena & KV tiering), RFC-004 (serve), RFC-005 (heterogeneous PP)
- **Hard constraint**: everything added to `core/` stays pure C++20 — no OS, socket, GPU or `<filesystem>` headers. File access continues to arrive through `core::IByteRegion`, decompression kernels through `IKernelExecutor`, and process/IO concerns stay in `pal/`.

## 1. Motivation

Today weft loads HuggingFace `safetensors` with AWQ/GPTQ 4-bit group-128 weights and
supports Qwen2/2.5/3, Llama 3, Mistral and Mixtral. Three gaps limit who can actually
use the engine:

1. **Distribution format.** Most consumer 4-bit models on the internet are single-file
   GGUF (`Q4_0`, `Q4_K_M`, `Q8_0`). Requiring an HF repo plus our own quant scheme
   excludes that ecosystem, and GGUF's block formats are *different* from AWQ/GPTQ
   (32-element blocks with fp16 scales, 256-element superblocks with 6-bit sub-scales),
   so "just rename the file" does not work.
2. **Agent surface.** `weft serve` speaks plain chat completions. Tool calling and
   reasoning-model output splitting (`reasoning_content`) are table stakes for a v0.1
   dashboard and for anyone wiring weft into an agent loop.
3. **Model skeletons.** Phi-3/Phi-4 and InternLM/InternLM2 fuse QKV and gate/up into
   single tensors and use non-Llama RoPE variants (`linear`, `dynamic`, `yarn`). We
   currently reject them.

The advisor catalogue is also compiled in; operators want to hot-patch it (new
releases, customer-private quants) without rebuilding the binary.

---

## 2. Stage A — GGUF v2/v3 + external advisor catalogue

### 2.1 Reader: `core/gguf.hpp` / `core/src/gguf.cpp`

Zero-dependency parser over an already-mapped region. No allocation beyond the
metadata vectors, and parsing happens once at load.

```cpp
namespace udf::core {

enum class GgufValueType : std::uint32_t {  // on-disk ids, spec-fixed
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6,
    Bool = 7, String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
};

enum class GgmlType : std::uint32_t {       // tampered values are rejected, not guessed
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, BF16 = 30,
};

struct GgufTensorInfo {
    std::string name;                 // raw GGUF name, normalised later (2.3)
    std::array<std::uint64_t, 4> dims{};
    std::uint32_t n_dims = 0;
    GgmlType type = GgmlType::F16;
    std::uint64_t data_offset = 0;    // relative to the aligned data section
    [[nodiscard]] std::uint64_t byte_size() const noexcept;  // blocks * block_bytes
};

struct GgufValue;  // tagged union; arrays nest one level (spec allows that)

class GgufReader {
public:
    /// Validates magic "GGUF", version in {2,3}, all offsets/sizes inside `region`.
    [[nodiscard]] Status open(IByteRegion& region);
    [[nodiscard]] std::uint32_t version() const noexcept;
    [[nodiscard]] std::uint64_t alignment() const noexcept;   // default 32
    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;
    [[nodiscard]] const GgufValue* find_meta(std::string_view key) const noexcept;
    [[nodiscard]] Result<std::string_view> tensor_bytes(const GgufTensorInfo&) const;
private:
    // header: magic, u32 version, u64 tensor_count, u64 kv_count,
    //         then kv pairs, then tensor infos
};

}
```

Validation rules (all return a structured `Status`, never UB):

- magic must be `"GGUF"`; version must be 2 or 3; `tensor_count`/`kv_count` bounded by
  the remaining byte count so a corrupt header cannot make us allocate gigabytes.
- every `data_offset + byte_size <= region.size() - data_start`.
- `n_dims <= 4`, each `dims[i] > 0`, `alignment` a power of two >= 8.
- duplicated tensor names rejected at open.

### 2.2 Quantised block layouts: `core/gguf_quant.hpp`

Reference (scalar, branch-free) dequantisation lives in `core/` so every backend has a
ground truth and the test suite can assert bit-exactness. Sizes are `static_assert`ed.

| GGML type | block | elements | block bytes | bits/weight | formula |
|---|---|---|---|---|---|
| `Q4_0` | `{u16 d; u8 qs[16];}` | 32 | 18 | 4.5 | `v = d * (nibble - 8)` |
| `Q5_0` | `{u16 d; u8 qh[4]; u8 qs[16];}` | 32 | 22 | 5.5 | `v = d * ((nibble \| (highbit << 4)) - 16)` |
| `Q8_0` | `{u16 d; i8 qs[32];}` | 32 | 34 | 8.5 | `v = d * q` |
| `Q4_K` | `{u16 d, u16 dmin, u8 scales[12], u8 qs[128];}` | 256 | 144 | 4.5 | 6-bit sub-scale/min per 32-group |
| `Q6_K` | `{u8 ql[128]; u8 qh[64]; i8 scales[16]; u16 d;}` | 256 | 210 | 6.5625 | 6-bit quant + 8-bit sub-scale |

`Q4_K` per 32-element group `j`: unpack the 6-bit `sc`, `m` from `scales[]` (the
12-byte packing: groups 0..3 take `scales[j] & 63` / `scales[j+4] & 63`, groups 4..7
combine the high bits of `scales[j-4] >> 6`), then `v = d * sc * q - dmin * m`.

**`Q4_K_M` is not a block type.** It is a per-tensor recipe: attention `v` and
`ffn_down` stay `Q6_K`, everything else is `Q4_K`. The loader therefore reports the mix
per tensor from the file's own `type` field and never assumes a single codec. The
advisor/report surface must show the real split, e.g. `Q4_K_M (36 x Q4_K, 8 x Q6_K)`.

Reference API:

```cpp
void dequant_q4_0(const void* blocks, float* out, std::size_t elems) noexcept;
void dequant_q8_0(const void* blocks, float* out, std::size_t elems) noexcept;
void dequant_q4_k (const void* blocks, float* out, std::size_t elems) noexcept;
void dequant_q6_k (const void* blocks, float* out, std::size_t elems) noexcept;
```

### 2.3 Tensor-name normalisation: `core/src/gguf_names.cpp`

The engine speaks one vocabulary (`model.layers.N.self_attn.q_proj.qweight`, ...).
GGUF uses llama.cpp's. Normalisation happens at index time — exactly like the existing
Mixtral `block_sparse_moe` / `w1..w3` alias step — so backends and the model digest
never see raw GGUF names.

| GGUF | internal |
|---|---|
| `token_embd.weight` | `model.embed_tokens.weight` |
| `output.weight` / `output_norm.weight` | `lm_head.weight` / `model.norm.weight` |
| `blk.N.attn_norm.weight` | `model.layers.N.input_layernorm.weight` |
| `blk.N.ffn_norm.weight` | `model.layers.N.post_attention_layernorm.weight` |
| `blk.N.attn_q/k/v/o.weight` | `model.layers.N.self_attn.{q,k,v,o}_proj.weight` |
| `blk.N.attn_q.bias` | `model.layers.N.self_attn.q_proj.bias` |
| `blk.N.ffn_gate/up/down.weight` | `model.layers.N.mlp.{gate,up,down}_proj.weight` |
| `blk.N.ffn_gate_inp.weight` | `model.layers.N.mlp.gate.weight` (MoE router) |
| `blk.N.ffn_{gate,up,down}_exps.weight` | `model.layers.N.mlp.experts.<e>.{gate,up,down}_proj.qweight` (3-D tensor split into per-expert slices) |
| `blk.N.attn_q_norm/k_norm.weight` | `...self_attn.q_norm/k_norm.weight` |

`general.architecture` maps to `ModelConfig`:

| GGUF arch | `model_name` | arch kind | notes |
|---|---|---|---|
| `llama` | `llama` | Dense | split `q/k/v` (already handled) |
| `qwen2` / `qwen2moe` | `qwen2` / `qwen2_moe` | Dense / MoE | ChatML |
| `phi3` | `phi3` | Dense | fused `qkv_proj` / `gate_up_proj` (3.3) |
| `internlm2` | `internlm2` | Dense | fused `wqkv` |
| `mixtral` | `mixtral` | MoE | per-expert 3-D |

### 2.4 Kernel integration (three backends, one contract)

`IKernelExecutor` gains one virtual with a default `NotSupported`, so existing
backends keep compiling and the CPU session provides the reference path:

```cpp
/// Row-major quantised GEMV/GEMM for GGUF block types. `w` is the raw block array.
virtual Status linear_gguf(const void* x_f16, const QuantLinearHandle& w,
                           void* out_f16, std::uint32_t rows) = 0;
```

| backend | `Q4_0` / `Q8_0` | `Q4_K` | `Q6_K` |
|---|---|---|---|
| CPU | NEON `SDOT` / AVX2 `_mm256_maddubs_epi16` on pre-expanded int8 blocks; Q4_0 scale folded once per 32 | scalar 6-bit unpack + fma, unrolled by superblock | scalar, 16-wide |
| CUDA | existing W4A16 tile kernel with the `q - 8` bias folded into `zero`; `Q8_0` reuses the W8 path | dequant-to-shared then `wmma` (v1), dedicated `Q4_K` tile in v2 | dequant-to-shared |
| Metal | `half` dot in `half4` lanes | dequant in registers per 256-block | same |

Design rules:

- **No dequant-to-float materialisation of the whole matrix** — decode is bandwidth
  bound and expanding 4.5 bpw to 16 bpw destroys the win. Dequantise into registers /
  shared memory per tile.
- Alignment: GGUF blocks are 32/256 elements; a row length must be a multiple of the
  block size or the loader rejects the tensor (all real checkpoints satisfy this).
- `QuantLinearHandle` grows a `GgufBlockKind kind` tag so the planner can estimate
  bytes/token from the true bpw instead of assuming 4-bit.

### 2.5 Loader wiring

`HfModelLoader` becomes `ModelLoader` with two front-ends behind the same
`SafetensorsWeightLoader`-shaped interface used by backends:

```cpp
struct ModelSource { std::string dir; std::string gguf_path; bool prefer_gguf; };
Status open_model(const ModelSource&, GgufReader* gguf_out, HfModelLoader* hf_out);
```

Because normalisation produces internal names and `IByteRegion` gives a plain byte
view, `apply_layer_slice()` and the PP split logic keep working unchanged: a GGUF head
loads `blk.0..split-1`, the tail loads the rest plus `output.weight`. The stage contract
digest is computed over the **normalised** tensor list, so a GGUF and an equivalent
safetensors build of the same model can be compared (they will differ — different
quantisation — but the digest is still a stable identity).

### 2.6 External, hot-reloadable advisor catalogue

Today `advisor_model_catalog()` returns a compiled-in `static const vector`.

```cpp
/// core/model_advisor.hpp
struct AdvisorCatalogSource {
    std::string_view json;        // empty => built-in table
    std::string_view origin;      // for error messages ("/etc/weft/catalog.json")
};
Status load_advisor_catalog(AdvisorCatalogSource src, std::string* err);  // validate + swap
const AdvisorModelSpec* find_advisor_model(std::string_view id) noexcept;
```

Schema (versioned, unknown fields ignored):

```json
{
  "schema_version": 1,
  "models": [
    {"id": "qwen2.5-7b", "family": "qwen2.5",
     "repo": "Qwen/Qwen2.5-7B-Instruct-AWQ",
     "layers": 28, "hidden": 3584, "kv_heads": 4, "head_dim": 128,
     "native_context": 32768, "weights_gib": 4.5, "params_b": 7.0,
     "moe": false, "active_weights_gib": 4.5, "note": "..."}
  ]
}
```

Validation: ids unique and non-empty, `layers/hidden/kv_heads/head_dim > 0`,
`weights_gib > 0`, MoE entries require `active_weights_gib <= weights_gib`. A failed
reload keeps the previous table and logs the reason — the advisor must never end up
empty.

Hot reload: `pal/` watches the file (inotify / kqueue / `ReadDirectoryChangesW`) and
`weft serve` re-reads on change and on `SIGHUP`; `weft recommend --catalog <path>`
reads it once. Because parsing is pure C++ (reuse the JSON reader already in
`hf_model_loader.cpp`), `core/` stays platform-free; only the watch lives in `pal/`.

---

## 3. Stage B — Agent protocol, reasoning split, more skeletons

### 3.1 OpenAI `tools` / `tool_calls` (`apps/weft/cmd_serve.cpp`)

Request additions (parsed by the existing hand-written JSON reader, extended for
arrays of objects):

```json
{"tools":[{"type":"function","function":{"name":"get_weather",
          "description":"...","parameters":{"type":"object","properties":{}}}}],
 "tool_choice":"auto"}
```

Message additions: `role: "tool"` with `tool_call_id`, and assistant messages carrying
`tool_calls[]`.

Response shape (streaming and non-streaming):

```json
{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",
   "function":{"name":"get_weather","arguments":"{\"city\":\"Pa"}}]}}]}
```

Implementation notes:

- **No grammar engine in Stage B.** We prompt with a rendered tool preamble
  (`core/chat_template` gains `render_tool_preamble`) and stream the model's text. A
  small `core/tool_call_stream.hpp` state machine scans for the family's call markers
  (`<tool_call>{...}</tool_call>` for Qwen, `<|python_tag|>` for Llama 3.1) and, once
  inside, routes characters into `arguments` instead of `content`.
- `finish_reason` becomes `"tool_calls"` when at least one call closed.
- `tool_choice: "none"` suppresses the preamble so the model cannot call; a forced
  function pre-fills the name.
- Malformed JSON inside a call is passed through verbatim with `finish_reason:
  "tool_calls"` plus a `weft.warning` field — never silently repaired, because the
  caller owns the schema.
- `GET /v1/system/telemetry` gains `tool_calls_total` and `tool_calls_malformed`.

Pure-core, allocation-free state machine:

```cpp
enum class ToolScanState { Idle, InContent, InCall, Done };
class ToolCallStream {
public:
    void reset(std::string_view open_marker, std::string_view close_marker) noexcept;
    /// Consumes one decoded piece; appends to `content` or `arguments`.
    PieceRoute push(std::string_view piece, std::string& content, std::string& arguments) noexcept;
};
```

### 3.2 `reasoning_content` split

Reasoning models (QwQ / Qwen3-thinking, DeepSeek-R1 distills) emit their chain of
thought first. Stage B adds:

- `core/reasoning_stream.hpp`: a marker-driven splitter shaped like
  `ToolCallStream`. Per family: `think_open` / `think_close`, plus a `require_open` flag
  for models that only emit the close marker.
- Response: `delta.reasoning_content` next to `delta.content` (the DeepSeek field name,
  which most clients already understand), and on the non-streaming path
  `message.reasoning_content`. `usage.completion_tokens_details.reasoning_tokens`
  reports the split.
- Off by default for non-reasoning models (`ModelConfig::reasoning_markers` empty means
  the splitter is bypassed at zero cost).
- The dashboard renders `reasoning_content` in a collapsed block.

Both splitters are pure text state machines tested against adversarial input (marker
split across two tokens, nested markers, unterminated call at EOS).

### 3.3 Fused projections: `qkv_proj` / `gate_up_proj`

Phi-3/Phi-4 ship `qkv_proj.weight` (`[3*d_model, d_model]`, q/k/v interleaved by head
for Phi-4) and `gate_up_proj.weight` (`[2*intermediate, d_model]`); InternLM ships
`wqkv`. Two options were considered:

- **A. Split at load** (chosen). The loader exposes row-range views:
  `QuantLinearHandle` already carries `data_offset` + `rows`, so `q_proj` becomes the
  same handle with `rows = d_model` and offset `0`, `k_proj` offset `d_model`, etc.
  Nothing downstream changes, zero extra memory, and fused and unfused checkpoints take
  the identical runtime path.
- B. A runtime fused kernel computing q/k/v in one pass. Better prefill throughput but
  touches every backend; deferred to v0.2.

`ModelConfig` gains:

```cpp
enum class FusedLayout : std::uint8_t {
    None, QkvContiguous, QkvHeadInterleaved, GateUpContiguous
};
FusedLayout fused_layout = FusedLayout::None;
```

With `QkvHeadInterleaved` (Phi-4) the split is per head
(`[q_h0,k_h0,v_h0,q_h1,...]`), so the loader builds three strided views instead of three
contiguous ones; `paged_attention` already consumes a row stride, which the handle
supports.

Mapping from GGUF/metadata: `phi3` => `QkvContiguous` + `GateUpContiguous`;
`internlm2` => `QkvContiguous`; anything else => `None` until proven.

### 3.4 RoPE variants: `core/rope.hpp`

`RopeScalingKind` becomes `{ None, Llama3, Linear, Dynamic, Yarn }`, all resolved into
the **same per-pair frequency table** the engine already computes and hands to
CPU/CUDA/Metal. That means no backend change at all — the reason the table was
extracted in v0.1 Phase A.

| kind | frequency / position transform |
|---|---|
| `Linear` | `inv_freq / factor`; positions unchanged |
| `Dynamic` | `Linear` with `factor` chosen per request from `prompt_len / original_max` |
| `Yarn` | yarn interpolation with `beta_fast`/`beta_slow` ramp, plus attention `mscale = 0.1*ln(factor)+1` on logits |

Config fields: `factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`,
`mscale`, `mscale_all_dim`, `truncate`. Dynamic needs a per-request table refresh; the
engine already rebuilds when `rope_scaling_active()`, so it becomes
`rope_table_for(prompt_len)` with a two-entry cache.

`mscale` is the only piece that cannot live in the table — it multiplies Q.K before
softmax, so `paged_attention` gains a scalar `attn_scale` argument defaulting to
`1/sqrt(head_dim)`. Three call sites, no new dependency.

---

## 4. Test plan

| Area | Test | Assertion |
|---|---|---|
| GGUF header | `test_gguf_reader` | v2 and v3 fixtures parse; truncated header, bad magic, version 1, offset past EOF, duplicate names all return errors (no crash, no huge allocation) |
| Blocks | `test_gguf_quant` | reference dequant vs independent Python-generated vectors, <=1e-6 abs; `static_assert` on every block size; `Q4_K` 6-bit unpack covers all 8 groups |
| Names | same file | every row in 2.3 round-trips; an unknown tensor is rejected, not guessed |
| Cross-backend | extend `test_cuda_execution` / `test_metal_execution` | CPU/CUDA/Metal GGUF GEMV agree <=1e-3 relative on the same blocks |
| End-to-end | `test_gguf_model` | tiny synthetic `Q4_0` and `Q4_K_M` (mixed) checkpoints load through `ModelLoader` and generate within tolerance of an F16 build |
| Advisor catalog | `test_model_advisor_and_templates` | valid external JSON replaces the table; bad JSON keeps the old one; MoE with `active > total` rejected |
| Tools | `test_tool_protocol` | streaming call routed to `arguments`; malformed JSON passes through with a warning; `tool_choice:none` suppresses the preamble; correct `finish_reason` |
| Reasoning | same file | marker split across token boundaries; unterminated block at EOS; counts match |
| Fused | `test_fused_projections` | split views reproduce unfused logits <=1e-5; Phi-4 head-interleaved ordering matches a reference permutation |
| RoPE | extend `test_model_advisor_and_templates` | `linear`/`dynamic`/`yarn` tables match reference formulas; `mscale` applied once |
| Purity | `test_cluster_transport` / `test_pp_fault_recovery` audit | still zero OS/GPU/socket headers in `core/` |

Regression gates unchanged: `-Wall -Wextra -Wpedantic -Werror`, `-UNDEBUG`, zero heap
allocation inside `MvpEngine::step` and the scheduler loop.

## 5. Milestones

| Step | Deliverable | Exit criteria |
|---|---|---|
| A1 | `GgufReader` + normalisation + fixture tests | reads tiny `Q4_0`/`Q8_0` models, 0 warnings on both platforms |
| A2 | CPU reference kernels + `linear_gguf` CPU path | token-identical to an F16 build; >=60% of F16 GEMV bandwidth |
| A3 | `Q4_K`/`Q6_K` (the `Q4_K_M` mix) | same criteria; advisor reports the real per-tensor mix |
| A4 | CUDA + Metal kernels | within 5% of CPU reference tok/s per watt on 3090 / M3 |
| A5 | External advisor JSON + hot reload | reload without restart; bad file keeps serving |
| B1 | `tools`/`tool_calls` + splitter | OpenAI SDK client round-trip against `weft serve` |
| B2 | `reasoning_content` | streaming split correct on QwQ-style output |
| B3 | `linear`/`dynamic`/`yarn` + `attn_scale` | long-context synthetic task passes |
| B4 | fused `qkv`/`gate_up` (Phi-3/4, InternLM) | token-identical to a split reference |

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| GGUF variants in the wild (imatrix, custom arch strings) | load failures | strict schema check + explicit "unsupported arch X" error; never guess |
| `Q4_K` 6-bit packing is easy to get subtly wrong | wrong logits, silently | reference implementation + Python-generated golden vectors, bit-exact |
| Dequant-to-float in a hot loop | kills the bandwidth win | per-tile register/shared dequant only; benchmark gate in A2/A3 |
| Tool-call parsing is model-specific | brittle agent UX | marker table per family, pass-through on failure, never invent arguments |
| `mscale`/`dynamic` needs per-request tables | cache thrash | two-entry cache keyed by `(kind, prompt_bucket)` |
| External catalogue drift | advisor lies | schema version + `weights_gib` sanity bounds vs `params_b` |
| Fused head-interleaved splitting | wrong permutation => garbage | reference permutation test before wiring Phi-4 |

## 7. Out of scope

- GGUF **writing** / quantisation from FP16 (we read, we do not produce).
- Jinja `chat_template` evaluation (we keep the explicit template families).
- Tool *execution* — weft returns the call; the caller runs it.
- Speculative decoding for GGUF models (block layout makes draft/target sharing
  non-trivial; revisit after A4).
