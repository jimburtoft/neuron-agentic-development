---
name: neuron-nki-writing
description: |
  Guide for writing and modifying NKI kernels. Covers new kernel creation from
  PyTorch/NumPy/natural language, editing existing kernels, adding shape/dtype support,
  refactoring tiling strategies, and implementing new features in NKI code.
  Use when user says "write NKI kernel", "convert PyTorch to NKI", "translate numpy to NKI",
  "create NKI kernel", "implement in NKI", "NKI version of", "how to write NKI kernel",
  "add support for <shape/dtype>", "modify this NKI kernel", "extend kernel to handle",
  "refactor tiling", "change tile size", "add batch dimension", "support variable length",
  "fix this kernel logic", "update kernel for gen4", or needs NKI API guidance for kernel changes.
argument-hint: "[operation, PyTorch/Numpy code, or existing kernel file]"
---

# Writing NKI Kernels

This skill guides writing and modifying NKI (Neuron Kernel Interface) kernels — from new kernel creation (PyTorch/NumPy/natural language translation) to editing existing kernels (adding shape/dtype support, refactoring tiling, implementing new features). Focus on correctness using documented APIs.

## Before Writing: Check for an Existing Kernel

**Do not start a new kernel until you have looked for an existing one.** Hand-written copies of the same kernel
(attention, RMSNorm, RoPE, GELU, residual + LayerNorm, ...) multiply quickly, lose their provenance, and some copies
end up wrong. Check, in order:

1. **Your workspace's kernel index**, if it has one (e.g. a `kernel-index.md` steering doc). It should name the
   champion per kernel family, its parity and timing evidence, and the known-wrong copies.
2. **The NKI Library** (`nkilib`) shipped with your SDK: `nkilib.core.*` and `nkilib.experimental.*`
   (attention, QKV with fused norm / RoPE, MLP, MoE, RMSNorm variants, GDN, ...). Pin to the SDK's tag.
3. **The stock compiler path.** For many element-wise ops and for small attention, the compiled PyTorch op is as fast
   as a hand kernel, and a custom-op boundary can cost more than the kernel saves. Benchmark it first.

If you copy or adapt a kernel, **start the file with a provenance line**:

```python
# source: <path | hf-repo | nkilib symbol>@<git sha | tag | sha256:...>; modified: <functional changes, or "none">
```

Use one `# source:` line per source. A new kernel says `# source: new (<project/task>, <date>)` and names any recipe it
borrows. If your workspace has a kernel index, add the new kernel to its family entry.

## When Compilation Fails

If you see a compilation error after running your kernel, do NOT iterate blindly — identify the error class FIRST:

- `parameter must be a function` → kernel-signature problem (a non-function decorated with `@nki.jit`, a helper with a wrong NKI arg count, or a `list` argument — use `tuple`)
- `failed to specialize` → a value isn't compile-time resolvable (loop bound, allocation dim, or a nested `def`)
- `exit status 70` / `Pass pipeline failed` → almost always SBUF/PSUM out-of-memory; read the backend log, not the Python traceback
- `failed to compile`, `BIR emission`, `MLIR verification failed`, any other RuntimeError → check dtype/shape constraints on the specific NISA op

**If your workspace keeps an error → cause → recipe reference (e.g. a `nki-compiler-errors.md` steering doc), read it before your second fix attempt.** The most common agent mistake is spending 10+ turns tweaking code for an error that requires a structural change.

## Critical: NKI Language Constraints

BEFORE writing any NKI code, read `references/nki-language-constraint.md` for the complete list of required and forbidden API patterns. Each rule is labelled with the release that made it a breaking change (`0.x.0+`), so the file covers every current release rather than one migration step. Violating ANY rule is a compilation failure.

### Hardware limits: don't hardcode the PSUM free dim

The PSUM free-dimension limit is generation- and dtype-gated and has changed
across releases. Current values:

- **gen2 / gen3:** 512 (one PSUM bank)
- **gen4:** 4096 for a `float32` `dst`, 8192 for a `bfloat16` `dst` (entire PSUM)

This is **not** a queryable `tile_size` field — `nl.tile_size.psum_bank_fmax` is
a fixed 512 (fp32 elements per bank) and is neither dtype- nor generation-aware,
so do not use it as the free-dim limit. Authoritative source: the `nc_matmul`,
`nc_matmul_mx`, and `dma_transpose` API blocks via `/neuron-nki-docs`. Treat any
PSUM free-dim number inlined in this skill's reference files as illustrative;
confirm against those API blocks.

`tile_size` *does* authoritatively report other limits — use it for those:
`nl.tile_size.pmax` (128), `nl.tile_size.psum_num_banks` (bank cycling),
`nl.tile_size.gemm_moving_fmax` (matmul moving-operand SBUF free dim), and
`nl.tile_size.sbuf_fmax` / `sbuf_fmax_bytes` (SBUF capacity).

## Quick Start

Minimal working kernel structure:

```python
import nki
import nki.isa as nisa
import nki.language as nl

@nki.jit
def my_kernel(input_hbm: nl.ndarray) -> nl.ndarray:
    """One-line description of kernel operation."""
    # 1. Allocate SBUF tile
    tile = nl.ndarray(input_hbm.shape, dtype=input_hbm.dtype, buffer=nl.sbuf)

    # 2. Load from HBM to SBUF
    nisa.dma_copy(dst=tile, src=input_hbm[0:input_hbm.shape[0], 0:input_hbm.shape[1]])

    # 3. Compute (example: element-wise exp)
    result = nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.sbuf)
    nisa.activation(dst=result, data=tile, op=nl.exp)

    # 4. Allocate and store to HBM
    output = nl.ndarray(input_hbm.shape, dtype=input_hbm.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=output, src=result)

    return output
```

## Remote Execution Note

This skill is primarily about **writing kernel code** — it works on any machine regardless of hardware. However, to **validate** the kernel (compile and run correctness tests), you need Neuron hardware.

If developing on a local machine without Neuron devices:
1. Write and edit the kernel locally using this skill's patterns and references
2. Copy the kernel + test script to your remote Neuron instance via `scp`
3. Compile and test remotely via SSH (see `/neuron-nki-debugging` skill for the remote debug workflow)
4. Profile remotely via SSH (see `/neuron-nki-profiling` skill for the remote profiling workflow)

The kernel code itself is fully portable — only execution requires Neuron hardware.

**The local simulator IS available and is the right first step.** `nki.simulate` runs on a
CPU-only machine via a Python 3.12 venv (`pip install --index-url
https://pip.repos.neuron.amazonaws.com nki`). Recommended policy:

- **Development, debugging, correctness iteration → simulator.** Seconds per launch, no
  capacity-block hours consumed.
- **Performance, MFU, DMA %, sync % → hardware only.** Never quote simulator wall-clock as
  kernel timing.
- **Final correctness validation → hardware required.** Simulator green is not ship-ready.
- **Anything published → hardware numbers only.**

Two limits to plan around: the simulator implements `sendrecv` + `core_barrier` but has **no
`all_reduce` / `all_gather` / `reduce_scatter`** backend; and it cannot reproduce SBUF
address collisions or DMA-ordering bugs (see "When Accuracy Validation Fails" below).
Setup details: the NKI CPU simulator page in the Neuron docs (`/neuron-nki-docs`).

## Complexity Assessment

Before reading references, classify the task to avoid unnecessary overhead:

**Simple** (element-wise op, single reduction, activation, layernorm, add/multiply):
- Use the Quick Start template and Step 4 API table directly
- Skip utility library references entirely
- **Start writing code immediately** — consult references only when stuck
- Target: working kernel within 5 minutes

**Medium** (matmul, softmax, multi-step fusion, transpose with tiling):
- Read `references/common-patterns.md`, `references/api-translation.md` and `references/memory-patterns.md`
- Skip utility library references unless tiling is complex
- Target: working kernel within 15 minutes

**Complex** (multi-head attention, transformer blocks, state-space models, MoE):
- Full reference loading appropriate
- Read utility selection guide and relevant patterns
- Target: working kernel within 30 minutes

**Start writing code as soon as possible.** Reference reading should supplement coding, not precede it. Write the kernel structure first, then consult references for specific API details as needed.

## Translation Workflow

### Step 1: Identify Operations

Map PyTorch/NumPy operations to NKI equivalents using `references/api-translation.md`.

### Step 2: Design Tiling Strategy

NKI operates on tiles with hardware constraints:

| Constraint | Limit | Notes |
|------------|-------|-------|
| Partition dimension (P) | ≤ 128 | First dimension of SBUF tensor |
| PSUM free dimension | 512 (gen2/3); gen4: 4096 fp32 / 8192 bf16 | For matrix multiply results — authoritative: `nc_matmul` doc block (see "Hardware limits" above) |
| `nc_matmul` stationary free (M per tile) | ≤ 128 | |
| `nc_matmul` moving free (N per tile) | ≤ 512 | Also bounded by one PSUM bank |
| **MatMul K (contraction)** | **≤ 128 per `nc_matmul`** | **Tile K in chunks of 128 — NOT 2048, despite what some docs suggest.** Accumulate partials in PSUM across K-tiles. |

> **SBUF free dim** and **MatMul K (contraction)** are not fixed constants — look
> them up rather than hardcoding. SBUF free-dim capacity is a per-partition byte
> limit (`nl.tile_size.sbuf_fmax` / `sbuf_fmax_bytes`, generation-/dtype-dependent).
> Per-instruction MatMul K is the partition dim, **K ≤ 128** (effective 256/512
> with `double_row` / Quad-MX packing). Authoritative source: the `nc_matmul`
> tile-size block in the `/neuron-nki-docs` skill (`api-nki-isa-tensor.md`).

For tensors exceeding these limits, tile explicitly. Two mechanisms, both remainder-safe:

- **`nl.tiles` / `nl.blocks` (NKI 0.7.0+, language-native)** — view the tensor as a grid
  addressed by tile coordinate, e.g. `src_tiles = nl.tiles(src, tile_shape=(128, 256))` then
  `src_tiles[i, j].data`. Prefer this when the alternative is hand-computed offsets and
  strides, and use `nl.alloc_tiles` / `nl.alloc_blocks` to allocate on-chip grids. Boundary
  tiles clamp to the real extent automatically. See `references/indexing-patterns.md`
  ("Tiled and Blocked Layouts").
- **`TiledRange` (nkilib helper)** — iterate a tiled dimension, giving `.start_offset` /
  `.size` per step for plain slicing. Still valid and widely used in nkilib kernels; see
  Utility Selection Guide below.

**SBUF reuse when looping over N-tiles**: the stationary tile is the same for every N, so
hoist its load outside the N-loop. A measured case without this hoist reached only MFU 15%
(DMA 95% bottleneck); with the hoist, MFU ~40%+.

### Critical NISA dtype constraints (MLIR verification failures if violated)

| API | Constraint | Error if violated |
|-----|-----------|-------------------|
| `nisa.tensor_scalar` | `operand0` and `operand1` must be **float32** (tiles of shape `[P, 1]` or scalar literals) | `'operand0' must be float32` |
| `nisa.tensor_tensor` | Both inputs must have **identical free dimension sizes** (no broadcasting) | `'dst' free total elements N != 'rhs' free total elements M` |
| `nisa.tensor_tensor_scan` | `initial` must be a **float32** scalar literal or float32 tile | `operand #3 must be ... 32-bit float, but got 'i32'` |
| `nisa.nc_n_gather` | `indices` must be **uint32** | `'indices' must be uint32` |
| `nisa.local_gather` | `index` must be **uint16** | gather index type mismatch |

- For `tensor_tensor` broadcasting: use `nisa.tensor_scalar(dst, data, op0=nl.multiply, operand0=scale)` when one operand is `[P, 1]`
- For gather indices: allocate with `nl.ndarray(..., dtype=nl.uint32)`, not `nl.int32`
- A `(1, N)` tensor is **not** the same as an `(N,)` tensor in NKI

### Step 3: Implement Memory Access

Consult the **Utility Selection Guide** to choose the right utilities for the kernel's access patterns,
then follow `references/memory-patterns.md` and `references/transpose-and-layout.md`:

- **Contiguous DMA:** For aligned, sequential access (most efficient)
- **Strided DMA:** Use `TensorView.slice(step=N)` for gather/scatter patterns (see transpose-and-layout.md)
- **Tiling loops:** Use `TiledRange` for dimensions requiring tiling with remainder handling
- **Transpose operations:** Use `nisa.nc_transpose()` for P↔F transpose, `TensorView` for layout manipulation
- **Partition broadcast:** Use `stream_shuffle_broadcast` when a bias/scale in partition 0 must reach all PEs
- **Buffer management:** Use `SbufManager` when the kernel has 4+ SBUF allocations or shared sub-functions

**Choosing HOW to move data.** DMA is the only path to/from HBM, and on v3+ it can also
transpose or add *during* the move. When picking a mover — plain copy vs `dma_transpose`
(transpose off PE) vs `dma_compute` (`A+B` off Vector/Scalar) vs gather/scatter, or sizing a
transfer to saturate bandwidth — see
the DMA sections of `/neuron-nki-docs` (and a hardware-constants steering doc, if your workspace has one).
Key defaults: target **>= 32 KiB per transfer** (the fixed DMA cost is ~1300 ns, so tiny
transfers are pathological); prefer `dma_transpose` over a PE transpose **only** when PE is
the bottleneck and DMA has headroom; **never** move a transpose onto DMA in a memory-bound
kernel; `dma_compute` is `nl.add`-only with <= 16 sources.

### Step 4: Add Compute Operations

Use ISA functions with explicit `dst` parameter:

```python
# Element-wise
nisa.activation(dst=result, data=input, op=nl.exp)
nisa.tensor_tensor(dst=result, data1=a, data2=b, op=nl.add)
nisa.tensor_scalar(dst=result, data=input, op0=nl.multiply, operand0=2.0)

# Reductions
nisa.tensor_reduce(dst=result, data=input, op=nl.add, axis=1)

# Matrix multiply
nisa.nc_matmul(dst=psum_result, stationary=a, moving=b)
```

### Step 5: Validate Complex Translations

**Important: Always compute reference results on CPU**, not on the XLA device. Every on-device XLA graph generates a separate NEFF file, making it hard to identify the NKI kernel's NEFF during profiling. Use `tensor.cpu()` before computing PyTorch/NumPy references.

For simple kernels (single operation, few tiles), comparing the final output against a PyTorch/NumPy reference is usually sufficient. For complex kernels with multiple computation stages, validate incrementally:

1. **Identify logical stages** in the source operation. For example, a fused attention kernel has: QK matmul → scale → mask → softmax → AV matmul.
2. **Translate and validate one stage at a time.** Write the first stage, store its output to HBM, and compare against the corresponding PyTorch intermediate. Only proceed to the next stage once the current one matches.
3. **Compose validated stages.** Once each stage is verified independently, connect them (keeping intermediates in SBUF instead of round-tripping through HBM) and validate the final output.

This catches translation errors early — a mismatch in the final output of a 5-stage kernel is much harder to diagnose than a mismatch after stage 2.

Use multiple complementary checks (atol/rtol, max absolute difference, tensor norm of the difference, cosine similarity) rather than relying on a single metric.

## Hardware Constraints Quick Reference

| Buffer | Max P | Max F | Use Case |
|--------|-------|-------|----------|
| `nl.sbuf` | 128 | `nl.tile_size.sbuf_fmax` (per-partition byte limit; gen/dtype-dependent) | General compute |
| `nl.psum` | 128 | 512 (gen2/3); gen4: 4096 fp32 / 8192 bf16 | MatMul accumulation |
| `nl.shared_hbm` | - | - | Input/output tensors |

## Loop Types

| Loop Type | Use Case | Unrolling |
|-----------|----------|-----------|
| `range(N)` | **Any compile-time-bounded loop** — the default | Full unroll |
| `nl.fori_loop(lower, upper, body_fun, step=1, unroll=None)` | Counted loop, **runtime or compile-time bound** | `unroll=None` (default): compiler decides. `unroll=False`: always a real on-device loop (bounds may be runtime). `unroll=True`: always fully unrolled at compile time (compilation fails if a bound is runtime-only) |
| `nl.while_loop(init, body_fun)` | **Data-dependent** condition-driven loop | Structured on-chip loop (not unrolled) |
| `nl.no_reorder()` (context manager) | Constrain scheduling of a region | n/a — a scheduling directive, not a loop |

**`nl.affine_range` / `nl.sequential_range` / `nl.static_range` are deprecated aliases for
`range()` — use `range()`.** All three are literally `return range(start, stop, step)` on the
default frontend and in the CPU simulator, and each carries an explicit *"This API is deprecated
and will be removed in future releases. Prefer using `range()` directly instead"* warning. They do
**not** differ in unrolling or scheduling:

- There is no "no unroll" or "partial unroll" variant. Every one of them fully unrolls.
- `nl.sequential_range` does **not** serialize execution or express a loop-carried dependency.
  Choosing it over `nl.affine_range` changes nothing. To constrain scheduling, use the
  `nl.no_reorder()` region; to carry state across iterations, keep it in SBUF/PSUM and mutate in
  place — correctness comes from the data dependency, not from the loop function.

**Forcing unrolling (NKI 0.8.0+):** `nl.fori_loop` is not only for runtime bounds — pass
`unroll=True` to require full compile-time unrolling of a constant-trip-count loop while keeping
the structured-primitive form (a callable body with state carried in SBUF/PSUM). Use `range(N)`
when a plain unrolled Python loop is all that is wanted.

**Runtime/data-dependent loops (NKI 0.7.0+):** use `nl.fori_loop` (counted, runtime bound) or
`nl.while_loop` (condition-driven), NOT `for i in nl.dynamic_range(...)` or bare `while reg:` —
`nl.dynamic_range` is removed in 0.8.0 (along with the `custom` frontend), and on 0.7.0 neither
works on the default `standard` frontend, where a runtime value has no value at trace time. Drive
loop bounds and `while` conditions with an `NkiScalar` from `nisa.scalar_load` — the `register_*`
APIs are deprecated in 0.8.0. See `references/nki-language-constraint.md` for the before/after patterns and rules, and
`/neuron-nki-docs` (api-nki-language-dims.md) for the `fori_loop` / `while_loop` API signatures.

## Common Patterns

For detailed code examples, anti-patterns, and production patterns (cumsum, rmsnorm_quant), see `references/common-patterns.md`.

### Element-wise Operations

- Reshape to 2D, tile P dimension (≤128), use `nisa.activation()` / `nisa.tensor_tensor()`

### Matrix Multiply — Key Rules

- Allocate PSUM: `nl.ndarray(..., buffer=nl.psum)` — uninitialized is correct; **do NOT `nisa.memset` the PSUM tile before the K loop**
- K-dimension loop: plain `range()` — the deprecated `nl.*_range` aliases are the same function and none of them serializes
- Control accumulation explicitly with `accumulate=(k_idx > 0)`: the first K tile overwrites (initializes) PSUM, later tiles accumulate — this replaces any separate memset/zero-init of PSUM
- Never write PSUM to HBM between accumulation steps
- Operands: stationary `[K≤128, M≤128]`, moving `[K≤128, N≤512/4096]`, result `[M, N]` in PSUM
- Copy PSUM→SBUF via `nisa.tensor_copy()` before further ops
- See `examples/simple_matmul.py` for complete examples

### Fused ScalarE Operations

- `nisa.activation(op=nl.exp, data=x, scale=s)` → `exp(x * s)` in one instruction
- Available: scale, bias, or both before any activation function

### Sequential Operations & Associative Scan

- Use `nisa.tensor_tensor_scan` instead of explicit sequential loops
- Pattern: `out[i] = op0(data[i], out[i-1]) op1 data1[i]`
- Multi-tile: pass final state as `initial=` to next tile's scan
- See `examples/associative_scan.py` for complete pattern

## Skill References

References are tiered to minimize overhead on simple tasks. Load only what you need based on the Complexity Assessment above.

### Always load (core references):
- `references/nki-language-constraint.md` - **MANDATORY**: Required and forbidden API patterns (version-gated per release), frontend selection, reference kernel template
- `references/common-patterns.md` - Full code examples: matmul PSUM accumulation, fused ScalarE, associative scan, production patterns
- `references/api-translation.md` - PyTorch/NumPy to NKI operation mapping
- `references/kernel-template.md` - Standard kernel template with self-contained utilities
- `references/indexing-patterns.md` - **Complete indexing guide**: memory-type rules (HBM/SBUF/PSUM), tiled/blocked layouts (`nl.tiles`, `nl.blocks`, `nl.alloc_tiles`), operation constraints (matmul/transpose/reduce), dynamic indexing with DGE modes
- `references/tile-grain-selection.md` - How to CHOOSE the `tile_shape` / `block_shape` values: size the tile to the consuming `nisa.*` op rather than to the tensor, keep the tunable grain at the block level, two-level loop structure. Authoring heuristics, not compilation rules

### Load when tiling or DMA patterns are needed (medium+ complexity):
- `references/memory-patterns.md` - DMA and tiling patterns with code examples
- `references/nkilib/core/tiled-range.md` - TiledRange: dimension tiling with remainder handling
- `references/nkilib/core/kernel-helpers.md` - Math helpers, SPMD, dtype utilities

### Load when layout manipulation is needed:
- `references/transpose-and-layout.md` - **Transpose and layout transformation guide**: nc_transpose, TensorView, array patterns, strided DMA, decision trees for layout operations
- `references/nkilib/core/tensor-view.md` - TensorView: zero-copy tensor manipulation

### API features documented in `/neuron-nki-docs` (query it, not duplicated here):
- **Native `NkiTensor` view methods** — composable, zero-copy views callable directly on a tensor: `slice`, `select`, `permute`, `broadcast`, `expand_dim`, `squeeze_dim`, `reshape_dim`, `flatten_dims`, `rearrange`, `reshape`, `view`, `vector_select`, plus query methods `is_contiguous` / `is_indirect` and low-level `ap` / `get_pattern`. These are the native tensor methods (e.g. `t.slice(1, 0, 256)`); the `TensorView` helper above wraps the same ops for composing complex 3D+ `.ap()` patterns. Look up signatures/examples via `/neuron-nki-docs` → `api-nki-tensor.md`.
- **Tensor indirection on compute ops (`.indirect()`)** — on NeuronCore-v4+, gather/scatter for **on-chip compute** (not just DMA): pass a `.indirect(index)` view as `dst` or `data` to `nc_matmul`, `nc_matmul_mx`, `tensor_tensor`, `tensor_scalar`, `tensor_reduce`, `tensor_copy`, `tensor_copy_predicated`, `tensor_scalar_reduce`, `tensor_scalar_cumulative`, `activation`, `activation_reduce`, `activate2`, `exponential`. Subject to quadrant/partition-alignment rules (group size 16 for vector/scalar/gpsimd, 32 for tensor engine). This extends the DMA-only `vector_offset` indirection to compute. Look up `NkiTensor.indirect` and the per-op notes via `/neuron-nki-docs`.

- **Running kernels from host code without a framework (NKI 0.8.0+)** — `nki.execute(kernel, *args, **kwargs)` runs one kernel on NumPy inputs, and takes either a `@nki.jit` kernel or a plain undecorated function (so a function another code path decorates can be run as-is, without adding `@nki.jit`); `nki.multi_rank_execute(kernel, world_size, per_rank_inputs)` runs it on several ranks at once, takes one `(args, kwargs)` pair per rank, and returns one result per rank. Do not start your own processes or loop `nki.execute` per rank. When ranks fail it raises `nki.MultiRankExecutionError`, whose `rank_failures` maps each failing rank id to its exception. `nki.simulate` / `nki.multi_rank_simulate` are the CPU-simulator counterparts. Signatures and examples: `/neuron-nki-docs` → `api-nki-tools.md`, `api-nki-errors.md`.
- **Per-kernel compile configuration (`nki.compiler.CompileConfig`, NKI 0.8.0+)** — compiler-side allocation and scheduling options for one kernel, passed as `@nki.jit(compile_config=...)`. Which option fixes which symptom: [Per-Kernel Compile Configuration](#per-kernel-compile-configuration-nki-080) below; every option's type and the enums: `/neuron-nki-docs` → `api-nki-compiler.md`.

### Load when advanced patterns are needed (complex kernels only):
- `references/performance-basics.md` - Optimization patterns (fusion, double buffering)
- `references/nkilib/core/allocator.md` - SbufManager: stack/heap SBUF allocation
- `references/nkilib/core/tile-info.md` - TiledDimInfo: tile tracking with subtile support
- `references/nkilib/ops/` - Copy/broadcast operations (stream-shuffle, tp-broadcast)
- `references/nkilib/types/` - Enum types and logging utilities
- `references/nkilib/patterns/` - Reusable kernel patterns (quantization, normalization, layout conversion, MoE)

### Bundled Source Code

Full source for nkilib/core utilities and subkernels:

- `references/nkilib/core/utils/` - Utility source (TensorView, TiledRange, kernel_helpers, SbufManager, etc.)
- `references/nkilib/core/subkernels/` - Reusable sub-operations (RMSNorm, LayerNorm, normalization utils)

## Configuration

**Default**: inline nkilib utility source directly into the user's kernel file from the bundled source above.
**If nkilib is installed** in the user's environment, use `from nkilib.core.utils.X import Y` imports instead.

## Utility Selection Guide

### Always Use

| Utility | Adopt When |
|---------|-----------|
| `div_ceil(n, d)` | Any tile count computation. **Never** write `(n + d - 1) // d` inline. |
| `kernel_assert()` | Any input validation. **Never** use Python `assert`. |

### Use When Pattern Matches

| Utility | Adopt When | Reference |
|---------|-----------|-----------|
| `nl.tiles` / `nl.blocks` | Addressing a tensor by tile (or block) coordinate instead of computing offsets and strides by hand | `references/indexing-patterns.md` ("Tiled and Blocked Layouts") |
| `nl.alloc_tiles` / `nl.alloc_blocks` | Allocating on-chip storage that is itself a tile/block grid | `references/indexing-patterns.md` ("Tiled and Blocked Layouts") |
| `TiledRange` | Tiled dimension iteration with remainder handling | `references/nkilib/core/tiled-range.md` |
| `TensorView` | Strided/interleaved DMA, broadcasting, reshape without copy, dynamic selection | `references/nkilib/core/tensor-view.md` |
| `stream_shuffle_broadcast` | Replicate partition-0 value (bias, scale) to all 128 partitions | `references/nkilib/ops/stream-shuffle-broadcast.md` |
| `SbufManager` | 4+ SBUF tensors or sub-functions sharing SBUF | `references/nkilib/core/allocator.md` |
| `NkiTensor` view methods | Zero-copy reshape/slice/permute/broadcast directly on a tensor (`t.slice(...)`, `t.reshape_dim(...)`, etc.) | `/neuron-nki-docs` → `api-nki-tensor.md` |
| `.indirect()` on compute ops | On-chip gather/scatter (NeuronCore-v4+) for matmul/tensor/activation ops via an index tensor | `/neuron-nki-docs` → `NkiTensor.indirect` |

**Specialized:** `TiledDimInfo` (subtile metadata), `tp_broadcast` (P→F broadcast, very rare).

### Decision Flowchart

```
Kernel needs tiling?
├─ Tiles addressed by coordinate (and would otherwise need manual offset/stride math)?
│  └─ Yes → nl.tiles(src, tile_shape=...) → src_tiles[i, j].data
│           Allocate on-chip grids with nl.alloc_tiles(...)
├─ Coarser transfer/reuse grain above the compute tile?
│  └─ Yes → nl.blocks(src, tile_shape=..., block_shape=...) → block.data for one DMA
├─ Plain iteration over a tiled dimension → TiledRange for each tiled dimension
│        Use div_ceil() for tile count computations
├─ Nested tiles (subtiles within tiles)?
│  └─ Yes → TiledRange supports nesting: TiledRange(outer_tile, subtile_size)
│           For CTE-style metadata tracking → also consider TiledDimInfo
└─ No tiling → Plain range()

Kernel accesses tensors non-contiguously?
├─ Strided/interleaved → TensorView.slice(step=N)
├─ Broadcasting → TensorView.broadcast(dim, size)
├─ Reshape without copy → TensorView.reshape_dim() / flatten_dims()
├─ Dynamic expert selection → TensorView.select(dim, scalar_offset)
└─ Simple contiguous → plain tensor[start:end, :]

Kernel needs to broadcast a scalar/vector to all partitions?
├─ 1D value in partition 0 → stream_shuffle_broadcast(src, dst)
└─ Column vector (P-dim) to row (F-dim) → tp_broadcast(src, dst, ...)

Kernel allocates many SBUF buffers?
├─ 4+ buffers, or sub-functions share SBUF → SbufManager
└─ 1-3 simple buffers → plain nl.ndarray(..., buffer=nl.sbuf)
```

## Coding Conventions

Follow these conventions unless the user's instructions or existing project style indicate otherwise.

- **Prefer `kernel_assert()` over Python `assert`** - Produces structured error messages (`[NCC_INKI016] Kernel validation exception: ...`) that clearly identify errors originating from NKI kernels, which is helpful when kernels run inside larger frameworks. The kernel template (`references/kernel-template.md`) provides an inline definition; alternatively, import from nkilib if installed.
- **Include docstrings** with Args/Returns/Notes sections for non-trivial kernels
- **Validate inputs** with shape checks before the kernel body
- **Use descriptive variable names** (e.g., `partition_idx` not `p`)

## Kernel Efficiency Guidelines

These are basic efficiency practices to follow when writing any kernel. They do not require
advanced allocation or pipelining — just sensible layout, tiling, and data flow choices.

### 1. Tensor Layout Flexibility (Conditional)

If the input/output tensor layout would make the kernel significantly harder to write
(e.g., requiring many strided DMAs or complex reshaping), ask the user:

> "The current tensor layout [describe issue] would require [strided DMA / reshaping].
> Would you allow changing the layout to [proposed layout]? This would simplify the
> kernel and improve performance."

Layout changes that typically help:
- Putting the reduction dimension last (contiguous in memory)
- Aligning dimensions to 128 (partition) and 512 (PSUM free)
- Transposing to avoid strided DMA patterns

### 2. Large Contiguous Free Dimension in DMA (≥2KB)

DMA efficiency depends on the **free dimension** (second dimension onwards) being large and **contiguous**
in memory. Target ≥2KB contiguous free dimension to saturate memory bandwidth.

**Key concept:** In a tile `[P, F]`, the partition dimension P (first dim) is distributed across
hardware partitions. The free dimension F (second dim onwards) should be large and contiguous.

| Data Type | Minimum Free Dimension (Contiguous) |
|-----------|-------------------------------------|
| float32   | 512 elements (2KB)                  |
| bfloat16  | 1024 elements (2KB)                 |
| float8    | 2048 elements (2KB)                 |

**What "contiguous" means:** The free dimension elements are adjacent in HBM memory with stride=1.

**Production example** from `mlp_tkg_gate_up_projection.py:169-181`:
```python
# Weight layout: [H, I] where I is the contiguous free dimension
# Load weight tile [HTile=2048, I] where I is large and contiguous
# HTile = 2048 for non-quantized (reshapes to [128, 16, I] in SBUF)

nisa.dma_copy(
    dst=weight_tiles[weight_idx][0:H0, 0:h1_tiles, 0:I],  # SBUF: [128, h1_tiles, I]
    src=unsharded_weight.ap(
        pattern=[
            [H1 * unsharded_weight.shape[1], H0],  # Partition dim
            [unsharded_weight.shape[1], h1_tiles], # Batch dim
            [1, I],                                # Free dim - contiguous (stride=1)
        ],
        offset=h_offset * dims.I + weight_shard_offset,
    ),
)
# Here I (intermediate dimension) is the large contiguous free dimension
```

**Why this matters:** Strided DMA (free dim not contiguous) has significant overhead.
If your tensor layout requires strided access, consider asking the user to change the layout
(see Tensor Layout Flexibility above).

### 3. Keep Intermediates in SBUF

Avoid unnecessary HBM round-trips by keeping intermediate results in SBUF between operations.

**Common pattern: MatMul → Element-wise → HBM**
```python
# MatMul result in PSUM
psum_result = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.psum)
nisa.nc_matmul(dst=psum_result, stationary=a, moving=b)

# Copy to SBUF for element-wise ops (PSUM → SBUF, no HBM)
sbuf_result = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
nisa.tensor_copy(dst=sbuf_result, src=psum_result)

# Element-wise activation in SBUF (still no HBM)
nisa.activation(dst=sbuf_result, data=sbuf_result, op=nl.gelu)

# Only final result written to HBM
nisa.dma_copy(dst=output_hbm, src=sbuf_result)
```

**Anti-pattern to avoid:**
```python
# BAD: Writing matmul result to HBM, then reading back for activation
nisa.dma_copy(dst=hbm_temp, src=psum_result)      # Unnecessary write
nisa.dma_copy(dst=sbuf_for_act, src=hbm_temp)     # Unnecessary read
nisa.activation(dst=sbuf_for_act, data=sbuf_for_act, op=nl.gelu)
```

### 4. Maximize Hardware Parallelism (P=128)

Always try to use the full partition dimension (128) for hardware parallelism.

**Production example** from `mlp_tkg_constants.py:156`:
```python
# Hardware partition dimension constraint - always use 128
_pmax = nl.tile_size.pmax  # Max partition dimension in SBUF = 128

# Derived dimensions maximize partition usage
H0 = _pmax  # 128 (partition dimension)
H1 = H // H0  # Remaining hidden dimension

# All SBUF tiles use full partition dimension
tile = nl.ndarray((H0, free_dim), dtype=dtype, buffer=nl.sbuf)  # [128, ...]
```

### 5. Minimum Tile Sizes

| Operation | Minimum Tile Size | Rationale |
|-----------|------------------|-----------|
| MatMul (nc_matmul) | (128, 512) | Partition=128, PSUM free=512 for pipelining |
| Vector/Scalar ops | (128, 64) | Partition=128, free dim ≥64 for efficiency |

**Production MatMul example** from `mlp_tkg_gate_up_projection.py:188-204`:
```python
# Standard matmul tile: stationary [128, T], moving [128, 512]
for i_tiles in TiledRange(I, dims._psum_fmax):  # _psum_fmax = 512
    nisa.nc_matmul(
        dst=result_psums[i_tiles.index][
            nl.ds(dims.column_tiling_dim * column_idx, T),
            0 : i_tiles.size,  # Up to 512
        ],
        stationary=hidden.ap(
            pattern=[[T * H1, H0], [H1, T]],
            offset=h_offset + column_tile_offset,
        ),
        moving=weight_tiles[weight_idx][
            0:H0,  # 128 partition dim
            column_tile_offset,
            nl.ds(i_tiles.start_offset, i_tiles.size),  # Up to 512
        ],
    )
```

**Vector/Scalar tile sizing** from `mlp_tkg_constants.py:194-206`:
```python
# column_tiling_dim sets the free dimension for vector/scalar ops
# (e.g., activation functions, element-wise ops after matmul)
# Minimum 64 ensures efficient hardware utilization
if T <= 32:
    column_tiling_dim = 32  # Small T: use 32
elif T <= 64:
    column_tiling_dim = 64  # Medium T: use 64 (minimum for efficiency)
else:
    column_tiling_dim = 128  # Large T: use 128
```


## Troubleshooting

**`nc_matmul` moving free dimension exceeds max (512 on gen3/gen4):**
- The moving tensor's free dimension is limited to 512 elements on trn2 (nc_version=3)
- If you need a larger tile (e.g., K_TILE=1024), split into two sub-matmuls of 512 each and process results separately
- This is common in flash attention when trying to increase K_TILE for fewer loop iterations

**SBUF out-of-memory (spilling to HBM):**
- trn2 has ~29MB of SBUF per NeuronCore. Monitor `spill_save_bytes` and `spill_reload_bytes` in profile output
- Declare buffers inside inner loops rather than outside (reduces address lifetime conflicts)
- Use `nl.sequential_range` for the KV loop to signal that tiles are processed one-at-a-time (reduces live buffer count)
- As a last resort, reduce tile sizes (K_TILE from 512 to 256, or head_dim tiles from 128 to 64)

**Kernel is vector-engine-bound despite being a matmul kernel:**
- Common root cause: too many type casts and copies in the inner loop
- Profile and check `vector_engine_instruction_count` vs `matmul_instruction_count`
- Optimization: cast tensors once before the inner loop rather than per-iteration (e.g., cast exp_scores to bf16 once, then slice for each V tile)
- Optimization: fuse scale/bias into `nisa.activation()` calls to reduce separate `tensor_scalar` instructions
- Optimization: increase tile sizes to reduce total loop iterations (fewer softmax reductions, corrections, copies per token)

**`attention_isa_kernel` produces wrong results or crashes at long sequences:**
- The private `attention_isa_kernel` from `neuronxcc.nki._private_kernels.attention` is known to break at >10,240 tokens
- For sequences longer than 10K tokens, use `attention_cte` from nkilib instead
- `attention_cte` supports longer sequences via tiled processing and is the production-grade path

**Flash attention head_dim > 128:**
- Standard flash attention kernels (including nkilib's `attention_cte`) assume head_dim ≤ 128 (= PMAX, the partition dimension)
- For models with head_dim=256 or 512 (e.g., Gemma4, Qwen3.5), you must split the head dimension into multiple 128-wide tiles and accumulate
- This significantly increases kernel complexity — consider the pipelined `nki_flash_attn_d256_pipe` pattern

**`nl.matmul` does not accept `dtype` kwarg:**
- Unlike PyTorch's `torch.matmul`, `nl.matmul` infers output dtype from inputs
- For bf16 inputs, PSUM accumulation is always fp32 internally — you don't need to specify it
- If you need explicit dtype control, use `nisa.nc_matmul` with explicit buffer placement

**3D tensor slice combined with indirect DMA causes OOB errors:**
- NKI does not support indirect indexing on 3D tensors for DMA operations
- Flatten or reshape to 2D before applying indirect DMA (gather/scatter) patterns
- For block-sparse attention with gather indices, pre-compute flat offsets on the host and pass as a 2D index tensor

**Softmax NaN with `-inf` mask values:**
- On Neuron, `exp(-inf)` in bf16 can produce NaN rather than 0 in some code paths
- Use `-9984.0` (LARGE_NEG constant, bf16-safe) or `-1e9` instead of `-inf` for attention mask padding
- This affects both NKI kernels and traced models using `torch.nn.functional.scaled_dot_product_attention`

## When Accuracy Validation Fails

If the kernel compiles and runs but the output is wrong (allclose False, ValidationException,
non-reproducible results), **triage before attempting fixes**. Run the same case in three
modes and read the pattern:

| fp32 sim | precise sim (`NKI_PRECISE_FP=1`) | Hardware | Diagnosis |
|---|---|---|---|
| FAIL | FAIL | FAIL | **Logic bug** — fix in the simulator (fastest iteration) |
| PASS | FAIL | FAIL | **Precision issue** — algorithm is sensitive to bf16 rounding |
| PASS | PASS | FAIL | **Hardware-specific** — LNC2, SBUF collision, or DMA ordering |

Then classify by correlation against the reference:

| Correlation | Likely cause |
|---|---|
| ~0 | Wrong data — layout mismatch, wrong tensor, wrong shard |
| ~0.5 | Partial correctness — half right, half wrong |
| ~0.99 | Precision — bf16 vs fp32 accumulation |
| ~1.0 but high reldiff | Scaling bug or SBUF address collision |

**Two bug classes the simulator CANNOT reproduce**, so do not conclude "it passes in sim,
therefore correct":
- **SBUF address collisions** — the simulator uses separate Python arrays and never has
  address collisions.
- **Uninitialized reads** — the simulator **NaN-initializes** unwritten memory; real SBUF
  contains garbage from previous operations. Fix with `nisa.memset(buffer, 0.0)` before a
  partial fill.

The simulator also does not model DMA ordering, so DMA-reordering bugs will not appear.

**Verify your reference first.** Before comparing dumps against a manually-run torch
reference, confirm your torch invocation reproduces the saved golden **exactly**
(max_diff = 0). Otherwise you are debugging against a second wrong answer.

**Non-determinism**: with a 14% failure rate, 10 runs all pass by chance 22% of the time
(`0.86^10`). **Use 50+ runs.** And beware the Heisenbug: enabling a per-instruction device
dump changes the NEFF, so if the dump suppresses the bug, it is schedule-sensitive.

**Tolerances**: `rtol=0.015, atol=1e-5` for simple kernels (single matmul);
`rtol=0.20, atol=0.015` for deep fused pipelines with many bf16 stages; cosine similarity
for FP8 quantized kernels. Report atol/rtol **and** max-abs-diff **and** cosine similarity —
a single metric hides failure modes.

One real API issue to know: `get_program_sharding_info()` returns `n_prgs=1` when
`program_ndim()==0` even though `nl.num_programs(0)` correctly returns 2 — so any LNC2
sharding decision based on it silently treats both cores as one program.

## Per-Kernel Compile Configuration (NKI 0.8.0+)

The guidelines above are code changes. When the code is sound but a profile still shows a
scheduling or allocation symptom, a `CompileConfig` on that one kernel can remove it without
rewriting the kernel:

```python
from nki.compiler import Allocation, CompileConfig, OptLevel

@nki.jit(compile_config=CompileConfig(allocation=Allocation.LINEAR, opt_level=OptLevel.O2))
def my_kernel(x):
    ...
```

- **Options are keyword-only and typed.** `CompileConfig(AddressRotation.AUTO)` is rejected;
  name every option. An enum-typed option takes the enum, not a bool:
  `address_rotation=AddressRotation.ENABLE`, never `address_rotation=True`. Types and enum
  members: `/neuron-nki-docs` → `api-nki-compiler.md`.
- **Most options need the new flow**, `allocation=Allocation.LINEAR`, which is opt-in and
  experimental; without `allocation` a kernel compiles in the current flow. Under another
  setting such an option has no effect, or `CompileConfig` raises `ValueError`.
- **Measure, don't assume.** The new flow can make a kernel faster or slower. Profile the
  current flow as a baseline, then `LINEAR`, then `OptLevel.O2`, and keep only the options
  that help (`/neuron-nki-profiling`).

| What the kernel or its profile shows | Try | Needs |
|---|---|---|
| A performance problem, and no idea which option helps | `opt_level=OptLevel.O2` (turns most of the options below on) | `LINEAR` |
| A DMA load waits for compute that reads a *different* tensor | `prefetch_auto=True` | `LINEAR` |
| A DMA load waits for compute that reads the *same* tile, e.g. one tile reused in a loop | `split_reused_buffers=True`; in the current flow `non_ssa_legalization=True` | `LINEAR` / current flow |
| The same data is loaded into SBUF again while the first copy is still there | `dma_copy_elim=True` | `LINEAR` |
| A copy only moves data the next instruction could read in place | `tensor_copy_elim=True` | `LINEAR` |
| Copies or zero memsets of 1- or 2-byte data take a noticeable share of engine time | `element_widening=True` | `LINEAR` |
| One engine is busy while another that could run the same work is idle | `engine_balancing=True` | `LINEAR` + `scheduling=True` |
| The compiler removes an instruction you need, such as a section you time on its own | `dead_code_elim=False` (new flow: also `remove_unused_instructions=False`, `remove_overwritten_writes=False`) | any flow |
| Explicit buffer lifetimes with `nki.experimental` (`ndarray(..., manual_free=True)`, `alloc_scope`, `tensor_free`) | `allocation=Allocation.LINEAR` (required) | — |
| The new allocation runs out of memory | change the kernel to fit, or `sbuf_allocation_fallback=True` | `LINEAR` |

Every option, with when to use it, its cost and its limits, plus the full tuning procedure:
`/neuron-nki-docs` → `deep-dives/nki-compile-config.md` ("Which option do I need?",
"How to tune a kernel").

## Related Skills

| Skill | Use When |
|-------|----------|
| `/neuron-nki-docs` | Look up specific API documentation |
| `/neuron-nki-debugging` | Debug compiler errors on device |
| `/neuron-nki-profiling` | Profile kernel performance |
| `/neuron-nki-profile-querying` | Query and analyze kernel profile data |

## Related Steering Docs

Optional workspace steering docs (not part of the upstream skill). Use them if your workspace provides them:

| Doc | Contents |
|-----|----------|
| `steering/kernel-index.md` | Champion kernel per family, with evidence, known-wrong copies and lineage -- check before writing a kernel |
| `steering/nki-compiler-errors.md` | Error string → cause → recipe for every common NKI compile failure |
| `steering/neuron-hardware-constants.md` | Engine frequencies, DMA bandwidth/latency formulas, SBUF/PSUM limits, cost model |
| `steering/tensor-engine-tiling.md` | PE row/column tiling, `max(N,L)` initiation-interval floor, instruction-fetch wall |
| `steering/nki.md` | Programming model, measured anti-patterns, profiler traps, megakernel composition |

