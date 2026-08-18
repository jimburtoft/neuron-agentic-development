# NCC Internal Compiler Errors

Detailed reference for `NCC_I*` codes (IIGCA, IBIR, IGCA — internal-error categories that emit "Please open a support ticket" but have known workarounds or root causes).

The compiler frames these as "internal errors" that should be reported to AWS. In practice, several of them have deterministic triggers and known workarounds. Try the workaround first; if it fails, file the ticket.

---

## NCC_IIGCA117 — Conflicting AP-level partition constraints

### Symptom

```
[INTERNAL_ERROR] [NCC_IIGCA117] Conflicting AP-level partition constraints detected within a constraint group.
```

### Root cause

The error fires when **two `nc_transpose` operations read partition-dim slices of the same SBUF buffer** within one kernel scope.

Example that triggers it:
```python
probs_pair = nl.ndarray((128, S_K), dtype=P.dtype, buffer=nl.sbuf)
# ... fill probs_pair ...
psum_a = nl.ndarray((S_K, 64), dtype=P.dtype, buffer=nl.psum)
psum_b = nl.ndarray((S_K, 64), dtype=P.dtype, buffer=nl.psum)
nisa.nc_transpose(dst=psum_a, data=probs_pair[0:64, :])       # partition-slice 0-63
nisa.nc_transpose(dst=psum_b, data=probs_pair[64:128, :])     # partition-slice 64-127
# FAIL: NCC_IIGCA117
```

The AP-level (Access Pattern) constraint solver cannot unify the partition access patterns for these sliced reads across two independent nc_transpose ops.

### Workaround

Split the paired SBUF into two separate SBUF allocations upstream. Each `nc_transpose` then reads a whole buffer, not a slice.

```python
# WORKAROUND: compute two separate SBUF buffers instead of one paired buffer
probs0 = nl.ndarray((64, S_K), dtype=P.dtype, buffer=nl.sbuf)
probs1 = nl.ndarray((64, S_K), dtype=P.dtype, buffer=nl.sbuf)
# ... fill probs0 and probs1 with the appropriate halves ...

psum_a = nl.ndarray((S_K, 64), dtype=P.dtype, buffer=nl.psum)
psum_b = nl.ndarray((S_K, 64), dtype=P.dtype, buffer=nl.psum)
nisa.nc_transpose(dst=psum_a, data=probs0)   # OK: reads whole probs0
nisa.nc_transpose(dst=psum_b, data=probs1)   # OK: reads whole probs1
```

### What is NOT the cause

Verified across 15+ bisection variants on SDK 2.31:

- **Not** the number of PSUM tensors (compiles fine at 4+).
- **Not** PSUM bank/address placement (`address=(bank, offset)` doesn't help).
- **Not** the optimization level — `-O1`, `-O2`, `-O3` all fail identically.
- **Not** the number of `nc_transpose` operations alone (4 sequential transposes on separate inputs: fine).
- **Not** using `nl.affine_range` or `nl.sequential_range` to wrap the ops.
- **Not** shared vs. duplicated stationary buffers like `v_sb`.

### Trigger condition (verified by A/B probe)

Two probes confirm the exact trigger:
- `nc_transpose(dst=X, data=SHARED_SBUF[part_dim_slice, :])` + `nc_transpose(dst=Y, data=SHARED_SBUF[other_part_dim_slice, :])` → **FAIL**
- `nc_transpose(dst=X, data=SBUF_A)` + `nc_transpose(dst=Y, data=SBUF_B)` → **OK**

Free-dim slicing (`sbuf[:, k_off:k_off+K_TILE]`) is SAFE — only partition-dim slicing triggers the constraint.

### Related SDK versions

Confirmed on SDK 2.31 / NKI 0.5.0. Not tested on earlier SDKs. The compiler team has been asked to fix the underlying constraint solver, but the workaround is stable.

### Reproducers

Build a minimal reproducer from the two A/B probes above: one kernel that issues both `nc_transpose` calls on partition-dim slices of one shared SBUF tensor (fails), and one that reads from two separate SBUF tensors (compiles).

---

## NCC_IIGCA118 — Allocator overflow (multi-head inline expansion)

### Symptom

```
[INTERNAL_ERROR] [NCC_IIGCA118] Allocator overflow ...
```

### Root cause

When a model has H heads and each head is processed by the same kernel, calling the kernel H times from Python causes the compiler to inline H instances, overflowing the allocator.

### Workaround (canonical multi-head NKI pattern)

Loop heads **inside** the kernel with `nl.static_range(H)` and hoist all scratch buffers outside the loop. Re-load per-head state from HBM at the start of each head iteration. This keeps physical allocation count constant in H.

```python
@nki.jit
def multi_head_kernel(hbm_in, hbm_state):
    # HOIST scratch buffers OUTSIDE the head loop
    scratch = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)

    for h in nl.static_range(H):
        # Re-load per-head state from HBM at each iteration
        nisa.dma_copy(dst=scratch, src=hbm_state[h])
        # ... process head h ...
```

Validated in Solar2 vllm-beta (64 heads, single kernel call).

---

## NCC_IBIR031 — nc_transpose dtype mismatch (CoreV3+)

### Symptom

On trn2 or newer (gen3+):
```
[NCC_IBIR031] nc_transpose input and output dtype must match
```

### Root cause

On CoreV3+, `nc_transpose` requires **identical input and output dtypes**. CoreV2 (inf2, trn1) silently upcast bf16 → fp32 during transpose to a PSUM tile, but CoreV3+ rejects this.

### Fix

Upcast the input to fp32 first, or match the PSUM dtype to the input dtype.

```python
# WRONG on CoreV3+ — bf16 input, fp32 PSUM output
tile_bf16 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
nisa.nc_transpose(tp, tile_bf16)  # ERROR: NCC_IBIR031

# CORRECT — upcast to fp32 first, then transpose
tile_fp32 = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
nisa.tensor_copy(tile_fp32, tile_bf16, dtype=nl.float32)
tp = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
nisa.nc_transpose(tp, tile_fp32)

# ALTERNATIVE — match dst dtype to input dtype
tp_bf16 = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
nisa.nc_transpose(tp_bf16, tile_bf16)  # OK: matching dtypes
```

---

## NCC_IBIR151 — PSUM transpose partition must be 0

### Symptom

```
[NCC_IBIR151] PSUM partition on transpose matrix multiplication outputs must be 0, got partition N instead!
```

### Root cause

`nc_transpose` destination in PSUM must start at partition 0. You cannot use partition-sliced PSUM destinations like `psum[64:128, :]` for `nc_transpose`.

### Fix

Use two separate PSUM buffers, each starting at partition 0:

```python
# WRONG — dst partition slice starts at 64, not 0
psum = nl.ndarray((128, D), dtype=P.dtype, buffer=nl.psum)
nisa.nc_transpose(dst=psum[0:64, :], data=X)      # OK
nisa.nc_transpose(dst=psum[64:128, :], data=Y)    # FAIL NCC_IBIR151

# CORRECT — two separate PSUM buffers
psum_a = nl.ndarray((64, D), dtype=P.dtype, buffer=nl.psum)
psum_b = nl.ndarray((64, D), dtype=P.dtype, buffer=nl.psum)
nisa.nc_transpose(dst=psum_a, data=X)
nisa.nc_transpose(dst=psum_b, data=Y)
```

Note: this is a different rule from partition-dim SBUF reads (NCC_IIGCA117). The PSUM-partition-must-be-0 rule applies specifically to the `nc_transpose` destination.

### Free-dim slicing is allowed

Free-dim slices of a shared PSUM destination are fine (the compiler's own attention kernel uses this pattern):

```python
psum = nl.ndarray((128, 2*D), dtype=P.dtype, buffer=nl.psum)
nisa.nc_transpose(dst=psum[:, 0:D],       data=X)     # OK: free-dim slice
nisa.nc_transpose(dst=psum[:, D:2*D],     data=Y)     # OK: free-dim slice
```

---

## NCC_IBIR228 — State buffer allocation error

### Symptom

```
[NCC_IBIR228] ...state buffer...
```

### Status

Fixed in SDK 2.27.0+. If you hit this on an older SDK, upgrade.

---

## NCC_IGCA078 — Explicit tile_position row-tiling rejected

### Symptom

```
[NCC_IGCA078] ...
```

Fires when you pass `tile_position=(64, 0)` with `tile_size=(64, 128)` to `nisa.nc_matmul` for explicit row tiling.

### Root cause

SDK 2.31 does not accept the explicit row-tiling form of `nc_matmul`. This appears to be a compiler bug specific to SDK 2.31; ticket filed with AWS.

### Workaround (implicit row tiling)

Omit `tile_position` and `tile_size`. Allocate a single 128-partition PSUM tile and issue two `nc_matmul` calls with `dst` arguments at disjoint partition slices. The compiler infers the row-tile placement from the PSUM partition offsets and emits parallel dispatch on the two systolic halves.

```python
# WRONG (SDK 2.31): explicit tile_position for row tiling
nisa.nc_matmul(dst=psum[0:64, :], stationary=stat_A, moving=mov_A,
               tile_position=(0, 0), tile_size=(64, 128))
nisa.nc_matmul(dst=psum[64:128, :], stationary=stat_B, moving=mov_B,
               tile_position=(64, 0), tile_size=(64, 128))  # NCC_IGCA078

# CORRECT (SDK 2.31): implicit row tiling
psum = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.psum)
nisa.nc_matmul(dst=psum[0:64, :],   stationary=stat_A[0:K, 0:64], moving=mov_A)
nisa.nc_matmul(dst=psum[64:128, :], stationary=stat_B[0:K, 0:64], moving=mov_B)
```

**Requirements for the implicit form to trigger row tiling:**
- Single shared 128-partition PSUM tile.
- Two `nc_matmul` calls with `dst` slices at `psum[0:64, :]` and `psum[64:128, :]`.
- `K <= 64` on both matmuls (otherwise there's nothing to tile).
- Do NOT pass `tile_position` or `tile_size`.
- BF16 or FP16 preferred; FP32 depends on shape.

See the `nc_matmul` tile-size block in the `/neuron-nki-docs` skill for the row-tiling API contract.

---

## Vector Engine PSUM-input limit (not an NCC_ code, but same class of workaround)

### Symptom

```
'nisa.scalar_tensor_tensor_arith' op 'src0' and 'src1' cannot both read from PSUM (Vector Engine limitation)
```

or the same message for `nisa.tensor_tensor_arith`.

### Root cause

The Vector Engine hardware can only accept **one PSUM operand per instruction**.
Attempting to pass two PSUM tensors as operands to a vector op (even if they are
disjoint slices of the same PSUM tile) is rejected at compile time.

### Fix

Copy one PSUM operand to SBUF first, then perform the vector op with one SBUF
input and one PSUM input.

```python
# WRONG
res = nl.ndarray(..., buffer=nl.sbuf)
nisa.scalar_tensor_tensor(
    dst=res,
    data=psum_A[0:64, :],       # PSUM
    op0=nl.multiply, operand0=1.0,
    op1=nl.add,
    operand1=psum_A[64:128, :], # PSUM -- REJECTED
)

# CORRECT -- copy one operand to SBUF first
sbuf_half = nl.ndarray((64, N), dtype=nl.float32, buffer=nl.sbuf)
nisa.tensor_copy(dst=sbuf_half, src=psum_A[0:64, :])
res = nl.ndarray(..., buffer=nl.sbuf)
nisa.scalar_tensor_tensor(
    dst=res,
    data=sbuf_half,              # SBUF
    op0=nl.multiply, operand0=1.0,
    op1=nl.add,
    operand1=psum_A[64:128, :],  # PSUM -- OK, only one PSUM input
)
```

### Impact on row-tile pattern

This limitation blocks fusing a "sum two PSUM halves" merge into a subsequent
vector op. Any row-tile pattern that needs to merge partition-half accumulators
from a shared PSUM must pay the tensor_copy cost. In one measured attention-backward kernel this made
the row-tile pattern for `attention_bwd` a net regression compared to the shipped
4-into-1-PSUM accumulate pattern.

### Related

- `NCC_IIGCA117` above -- separate issue with partition-dim SBUF slices.

---

## When to file a support ticket

For any `NCC_I*` code not documented above:

1. Capture the full error output with `NEURON_CC_FLAGS="--target trn2 --verbose=info"` and `XLA_IR_DEBUG=1`, `XLA_HLO_DEBUG=1`.
2. Find the compiler workdir at `/tmp/$USER/neuroncc_compile_workdir/` (if preserved on failure).
3. Preserve the KLIR intermediate at `/var/tmp/nki-intermediate-cache/nki_<version>/<hash>/*.json`.
4. Try to produce a minimal reproducer (< 50 lines of NKI code that triggers the same error).
5. Open an AWS Support case with the reproducer and the captured logs.

If the error message mentions a specific pattern (like "AP-level partition constraints"), try to identify a structural bisection point:

- Does it fire with 1 op of type X? With 2? With 2+another op Y?
- Which specific arg to which op is the trigger?
- Does the pattern go away with different buffer layouts?

Bisection reproducers are the fastest way to get an internal fix.
