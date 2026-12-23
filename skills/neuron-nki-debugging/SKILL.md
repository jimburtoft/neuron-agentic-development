---
name: neuron-nki-debugging
description: |
  This skill guides debugging NKI compilation errors on Neuron hardware. Use when
  encountering "compiler error on device", "debug NKI kernel", "test kernel on trn2/trn3",
  "neuronx-cc compilation failed", "validate kernel on hardware", "run kernel on trainium",
  or asking "how to debug NKI compilation errors on device".
argument-hint: "[kernel file]"
---

# Debugging NKI on Neuron Hardware

This skill provides a workflow for debugging NKI kernel compilation and execution on Trainium/Inferentia hardware.

## Quick Start

Minimal working example to test kernel compilation on device:

```python
import os
import torch
from torch_xla.core import xla_model as xm
import nki
import nki.language as nl
import nki.isa as nisa

os.environ["NEURON_CC_FLAGS"] = "--target trn2 --lnc 1"
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"

@nki.jit
def add_kernel(a_input, b_input):
    """Element-wise addition kernel."""
    a_tile = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_tile, src=a_input[0:a_input.shape[0], 0:a_input.shape[1]])

    b_tile = nl.ndarray(b_input.shape, dtype=b_input.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_tile, src=b_input[0:b_input.shape[0], 0:b_input.shape[1]])

    c_tile = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=c_tile, data1=a_tile, data2=b_tile, op=nl.add)

    c_output = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=c_output, src=c_tile)
    return c_output

# Get XLA device and run
device = xm.xla_device()
a = torch.ones((4, 3), dtype=torch.float16).to(device=device)
b = torch.ones((4, 3), dtype=torch.float16).to(device=device)

c = add_kernel(a, b)
print(c)  # Forces XLA compilation and execution
```

## Prerequisites

Before running kernels on device, resolve the NKI virtual environment path:

1. Check environment: `echo $NKI_VENV_PATH`
2. If empty, read `.claude/nki-dev-suite.local.md` and extract `nki_venv_path` from YAML frontmatter
3. If still not found, report: "NKI_VENV_PATH not configured. Set the environment variable or create .claude/nki-dev-suite.local.md with nki_venv_path in frontmatter."

Activate before running any device tests:
```bash
source $NKI_VENV_PATH/bin/activate
```

## Remote Execution

If developing on a local machine without Neuron hardware, all compilation and execution must happen on a remote Neuron instance via SSH.

**Workflow pattern:**
```bash
# 1. Write/edit kernel locally (your development machine)
# 2. Copy kernel to remote instance
scp -i $NKI_KEY my_kernel.py test_kernel.py $NKI_HOST:$NKI_WORKDIR/

# 3. Run test remotely — capture both stdout and stderr
ssh -i $NKI_KEY $NKI_HOST "source $NKI_VENV/bin/activate && \
  cd $NKI_WORKDIR && NEURON_RT_VISIBLE_CORES=0 python test_kernel.py" 2>&1

# 4. If compilation fails, the error appears in the SSH output
#    Edit the kernel locally, re-copy, and re-run (step 2-3)
```

**Debugging tips for remote execution:**
- Compilation errors appear in stderr — always capture with `2>&1`
- The error message includes the source file path ON THE REMOTE machine (e.g., `/home/ubuntu/nki-work/my_kernel.py:42`)
- Map remote line numbers back to your local file for editing
- Use `--verbose=info` in `NEURON_CC_FLAGS` for detailed compiler output when troubleshooting
- If the kernel compiles but you need to inspect compiler artifacts, they're in `/tmp/$USER/neuroncc_compile_workdir/` on the remote instance

**Iterative debug loop:**
```bash
# Quick re-run after local edit (single command)
scp -i $NKI_KEY my_kernel.py $NKI_HOST:$NKI_WORKDIR/ && \
ssh -i $NKI_KEY $NKI_HOST "source $NKI_VENV/bin/activate && \
  cd $NKI_WORKDIR && NEURON_RT_VISIBLE_CORES=0 python test_kernel.py" 2>&1
```

### Pre-flight checks (before the first remote compile)

Several common failures are host or cache problems, not kernel bugs. Rule them out before you
debug the kernel:

| Check | Why |
|-------|-----|
| Host has swap (`swapon --show`) | Neuron DLAMIs ship with no swap. `neuronx-cc` can use tens of GB of host RAM per compile, and concurrent compiles get OOM-killed with `[F137] neuronx-cc was forcibly killed`, which looks like a compiler error. Add swap: `dd` + `mkswap --force` + `swapon`, then verify that `swapon --show` is not empty. |
| LNC variable is `NEURON_LOGICAL_NC_CONFIG` | `NEURON_RT_LOGICAL_NEURONCORE_CONFIG` is silently ignored. The compile LNC must match the runtime LNC, or the load fails with `Mismatch detected between Runtime configuration and NEFF`. |
| Compiler, NKI and runtime come from one SDK release | Mixed components (for example a pip-installed `nki` from another release) often show up as out-of-bound / DGE errors at runtime. Compare `pip show nki neuronx-cc` with `dpkg -l \| grep aws-neuronx`. |
| Compile caches are fresh after a kernel edit | Framework compile caches key on the graph, not on kernel source, and the NKI trace cache does not see environment variables the kernel reads. After an edit, or for an env-switched A/B, clear the caches (`/var/tmp/neuron-compile-cache`, the framework's NEFF cache, `/var/tmp/nki-*cache*`) or set `NKI_ENABLE_TRACE_CACHE=0`. Then confirm that the NEFF hash changed. |
| The kernel is actually in the compiled graph | Framework rewrites (for example SDPA -> an attention kernel) can fall back silently. Grep the preserved compiler artifacts for `AwsNeuronCustomNativeKernel` and decode the `backend_config` `func_name`. |

Simulator caveat: `nki.simulate` does not check PSUM bank limits (one matmul/transpose destination
tile must fit in 2 KiB per partition, otherwise `NCC_IBIR110`), partition-start alignment (multiples
of 32), allocations with more than 128 partitions, or SBUF/PSUM capacity. A kernel that passes in the
simulator can still fail to compile on device for these reasons.

## Platform Detection

Before compilation, detect the current hardware platform:

**Current platform:**
`!neuron-ls | head -3`

### Platform Target Mapping

| Hardware | Instance | Target Flag | Generation |
|----------|----------|-------------|------------|
| Trainium 1 | trn1 | `--target trn1` | gen2 |
| Trainium 1n | trn1n | `--target trn1n` | gen2 |
| Inferentia 2 | inf2 | `--target inf2` | gen2 |
| Trainium 2 | trn2 | `--target trn2` | gen3 |
| Trainium 3 | trn3 | `--target trn3` | gen4 |

Match the `--target` flag and `platform_target` decorator argument to your detected hardware.

## Standard Debugging Workflow

### Step 1: Set Environment Variables

```python
import os

# Standard debugging flags (minimal, fast compilation)
os.environ["NEURON_CC_FLAGS"] = "--target trn2 --lnc 1"
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"

# Pin to a specific neuron core to avoid conflicts with concurrent sessions
os.environ["NEURON_RT_VISIBLE_CORES"] = "0"
```

| Flag | Purpose |
|------|---------|
| `--target` | Hardware platform (trn1, trn2, trn3, inf2) |
| `--lnc 1` | Single NeuronCore (simplifies debugging) |
| `NEURON_RT_VISIBLE_CORES` | Pin to specific core(s) — prevents contention when multiple agents run concurrently |

See `references/compiler-flags.md` for complete flag reference.

### Step 2: Apply Matching Decorator

```python
@nki.jit  # Must match --target and NEURON_PLATFORM_TARGET_OVERRIDE
def my_kernel(input_tensor):
    ...
```

The `platform_target` environment variable MUST match the `--target` in NEURON_CC_FLAGS.


### Step 3: Create Test Script

```python
import os
import torch
from torch_xla.core import xla_model as xm
import nki

os.environ["NEURON_CC_FLAGS"] = "--target trn2 --lnc 1"
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"

@nki.jit
def kernel(input_tensor):
    # Your kernel implementation
    ...
    return output_tensor

# XLA device execution pattern
device = xm.xla_device()
input_data = torch.randn((128, 512), dtype=torch.float32).to(device=device)

output = kernel(input_data)
print(output)  # Forces XLA compilation - triggers actual compilation
```

### Step 4: Run and Observe

```bash
source $NKI_VENV_PATH/bin/activate
python your_test_script.py
```

Compilation errors appear in the console output. The `print()` statement forces XLA compilation, which triggers the neuronx-cc compiler.

### Step 5: Validate Numerically

Compare device output against a **CPU-computed** reference using multiple complementary checks — no single metric catches all issues:

- **atol / rtol** (`torch.allclose`): Per-element pass/fail gate
- **Maximum absolute difference**: Worst-case outlier check
- **Norm of the difference tensor**: Detects widespread small drift
- **Cosine similarity**: Catches directional errors in high-dimensional outputs

**Important: Compute references on CPU, not on the XLA device.** Every XLA graph compiled on-device generates a separate NEFF file. Running reference operations (e.g., `torch.matmul`, `torch.softmax`) on the XLA device creates extra NEFFs, making it hard to identify which NEFF belongs to the NKI kernel during profiling.

```python
# CORRECT: Reference computed on CPU — only the NKI kernel generates a NEFF
cpu_input = input_data.cpu()
reference_output = reference_implementation(cpu_input)
device_output = output.cpu()

# Use dtype-appropriate tolerances
assert torch.allclose(device_output, reference_output, rtol=1e-5, atol=1e-8)
```

```python
# WRONG: Reference computed on device — generates an extra NEFF
reference_output = reference_implementation(input_data)  # Compiles to separate NEFF!
```

**For complex kernels where the final output is wrong:** decompose the kernel into logical stages and examine intermediate tensors at each boundary. Store intermediates to HBM temporarily, compare each against the matching reference stage, and binary-search for the stage that introduces the error. Once the failing stage is identified, test it with minimal input shapes (e.g., a single 128x128 tile) to isolate whether the issue is in the core logic or in tiling/boundary handling. Remove the debug stores once the issue is resolved.

## Compiler Artifacts Mode

For advanced debugging that preserves compiler outputs for inspection, use when you need to understand detailed compilation behavior. 

**When to use:** "compiler artifacts", "compiler flags", "inspect compiler log"

See `references/compiler-artifacts.md` for:
- Compiler debug flag configuration (`--verbose`, `--target`, `--lnc`)
- Finding the compiler temp folder
- Understanding generated artifacts (`*.neff`, `log-neuron-cc.txt`)

## Error Resolution

### Step 0: Look up the error in your lessons store first

Many compile and runtime errors recur across projects, and the fix is usually already recorded somewhere.
Look it up before your first fix attempt, then once more if your second attempt also fails.

- If your workspace keeps a lessons store (one file per lesson: the exact error string, scope, fix and evidence)
  with a search command, set `LESSONS_CLI` to that command and search for the **first error line verbatim**,
  then for the bare error code:
  ```bash
  $LESSONS_CLI error "[NCC_IBIR110] Matmult cannot write to multiple PSUM banks for architecture Trn2"
  $LESSONS_CLI error "NCC_IBIR110"
  ```
- If the store's CLI can also search task or project notes by error signature (for example
  `$LESSONS_CLI search --sig "<first error line>"`), run that too. Another project may already have
  root-caused the same error in its own notes before anyone wrote a lesson.
- With no store, grep your project notes and steering docs for the error code (`grep -rn "NCC_IBIR110" <docs>`),
  then use the tables below.
- **Record the lookup before you start investigating.** Put a checkbox in the task or investigation notes, such as
  `- [x] signature search: <lessons / notes found>` or `- [x] signature search: no match for "<error>"`, so a
  reviewer can see that the prior work was checked.
- Read the lesson's scope (SDK, NKI version, framework) before applying it. A fix recorded for another SDK
  release is a lead to re-test, not a verdict.
- **After you fix an error that had no lesson**, add one: the exact error line, the cause, the fix, the
  compiler/NKI versions, and a pointer to the reproducer. A fix that stays only in a chat transcript gets
  rediscovered by the next project.

### Error Categories

| Error Pattern | Category | Reference |
|--------------|----------|-----------|
| `NCC_EVRF*` | Verification error | See `references/ncc-verification-errors.md` |
| `NCC_EOOM*` | Out of memory | See `references/ncc-memory-resource-errors.md` |
| `NCC_IIGCA*`, `NCC_IBIR*`, `NCC_IGCA*` | Internal compiler error (some have known workarounds) | See `references/ncc-internal-errors.md` |
| `NCC_E*` (other) | Type/operation error | See `references/ncc-type-operation-errors.md` |

### Quick Reference

See `references/compiler-error-codes.md` for the complete index of all 28 NCC_* error codes.

### Common Error Quick Fixes

| Error Code | Category | Quick Fix |
|------------|----------|-----------|
| `NCC_EVRF001` | Unsupported operator | Use alternative operator from `neuronx-cc list-operators` |
| `NCC_EOOM001` | Memory exceeded | Reduce batch size, use tensor/pipeline parallelism |
| `NCC_EVRF007` | Instruction limit | Apply model parallelism |
| `NCC_EVRF005` | Unsupported FP8 type | Convert to float16/bfloat16 or use gen3+ hardware |
| `NCC_EARG001` | LNC configuration | Use supported LNC count for target hardware |
| `NCC_EVRF024` | Output tensor > 4GB | Reduce tensor size or use tensor parallelism |
| `NCC_IIGCA117` | 2 `nc_transpose` reading partition-dim slices of same SBUF | Split into 2 separate SBUF allocations before `nc_transpose`. See `references/ncc-internal-errors.md`. |
| `NCC_IIGCA118` | Multi-head allocator overflow | Loop heads INSIDE the kernel with `nl.static_range(H)`, hoist scratch buffers |
| `NCC_IBIR031` | `nc_transpose` dtype mismatch on CoreV3+ | Upcast bf16 to fp32 (or match dtypes) before transpose |
| `NCC_IBIR151` | PSUM transpose dst must start at partition 0 | Use two separate PSUM buffers, not partition-sliced dst |
| `NCC_IGCA078` | Explicit `tile_position=(64, 0)` rejected | Use implicit row tiling: no tile_position kwargs, disjoint dst partition slices in shared PSUM |
| `Vector Engine limitation: src0 and src1 both PSUM` | Vector op with 2 PSUM inputs | Copy one operand PSUM→SBUF first, then do the op with one PSUM + one SBUF input |

## Profiling (Optional)

To capture execution traces for profiling:

```python
# Add before running kernel
os.environ['NEURON_RT_INSPECT_ENABLE'] = '1'
os.environ['NEURON_RT_INSPECT_DEVICE_PROFILE'] = '1'
os.environ['NEURON_RT_INSPECT_OUTPUT_DIR'] = './output'
```

This captures NEFF (compiled binary) and NTFF (execution trace) files in the output directory.

## Complete Example

```python
import os
import torch
from torch_xla.core import xla_model as xm
import nki
import nki.language as nl
import nki.isa as nisa

# Standard debugging configuration
os.environ["NEURON_CC_FLAGS"] = "--target trn2 --lnc 1"

# Optional: Enable profiling
os.environ['NEURON_RT_INSPECT_ENABLE'] = '1'
os.environ['NEURON_RT_INSPECT_DEVICE_PROFILE'] = '1'
os.environ['NEURON_RT_INSPECT_OUTPUT_DIR'] = './output'
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"

@nki.jit
def softmax_kernel(input_tensor):
    """Simple softmax along last dimension."""
    # Load input tile
    tile = nl.ndarray(input_tensor.shape, dtype=input_tensor.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=input_tensor)

    # Compute softmax
    exp_tile = nl.ndarray(input_tensor.shape, dtype=input_tensor.dtype, buffer=nl.sbuf)
    nisa.activation(dst=exp_tile, data=tile, op=nl.exp)

    sum_tile = nl.ndarray((input_tensor.shape[0], 1), dtype=input_tensor.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=sum_tile, data=exp_tile, op=nl.add, axis=(1,))

    recip_sum = nl.ndarray((input_tensor.shape[0], 1), dtype=input_tensor.dtype, buffer=nl.sbuf)
    nisa.reciprocal(dst=recip_sum, data=sum_tile)

    result = nl.ndarray(input_tensor.shape, dtype=input_tensor.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=result, data=exp_tile, op0=nl.multiply, operand0=recip_sum)

    # Store output
    output = nl.ndarray(input_tensor.shape, dtype=input_tensor.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=output, src=result)
    return output

# Test execution
device = xm.xla_device()
x = torch.randn((64, 128), dtype=torch.float32).to(device=device)

y = softmax_kernel(x)
print(y)  # Triggers compilation

# Validate against PyTorch reference
reference = torch.softmax(x.cpu(), dim=-1)
assert torch.allclose(y.cpu(), reference, rtol=1e-4, atol=1e-6)
print("Validation passed!")
```

## Troubleshooting

**Compilation takes extremely long (>10 minutes) or hangs:**
- `-O3` optimization level rarely helps and can exceed instruction limits or increase tensor allocation. Stick with the default `-O2` (don't pass it explicitly — it's already applied)
- `-O1` compiles faster and produces identical performance for `torch_neuronx.trace()` encoder models
- If a 30+ layer model causes compiler ICE (internal compiler error with `stoi`), try reducing batch size or splitting into smaller traced modules

**Compiler produces EOOM (out-of-memory) errors:**
- EOOM001: SBUF exhausted. Reduce tile sizes, move buffers inside loops, use `nl.sequential_range` to limit live tensors
- EOOM002: PSUM exhausted. PSUM free dimension is limited to 512 (gen2/gen3) or 4096 (gen4). Reduce matmul output tile or split into sub-tiles
- Check for implicit spilling: large `affine_range` loops allocate all iterations simultaneously. Convert to `sequential_range` if buffers are the constraint

**Kernel compiles but produces wrong numerical results:**
- Check bf16 precision loss: intermediate accumulations must be in fp32 (especially softmax, reductions, running sums)
- Verify broadcast semantics: `nisa.tensor_scalar` broadcasts `(PMAX, 1)` over `(PMAX, F)`, but the source must actually be shape `(PMAX, 1)` — a `(PMAX, F)` tensor won't broadcast
- Validate against CPU reference with `cos_similarity > 0.999` for bf16 kernels (not just 0.99)
- For online softmax: ensure `running_max` is initialized to a large negative value (e.g., `-9984.0`), not zero

**`XLA_DISABLE_FUNCTIONALIZATION=1` needed for in-place operations:**
- In SDK 2.27, XLA functionalization breaks in-place tensor operations
- Set `os.environ["XLA_DISABLE_FUNCTIONALIZATION"] = "1"` before imports if using in-place ops
- This is a known SDK issue, not a kernel bug

**Compilation cache mismatches across SDK versions:**
- NEFFs compiled with one SDK version are NOT compatible with another
- Clear cache when switching SDKs: `rm -rf /var/tmp/neuron-compile-cache/`
- Symptom: kernel loads from cache but produces wrong results or crashes at runtime
- Kernel edit with no effect (bit-identical output and timing): the framework cache served the old NEFF. See "Pre-flight checks" above

**`[F137] neuronx-cc was forcibly killed` / `Compilation error ... operation=model_default`:**
- Host-RAM OOM-kill of the compiler, not a kernel or shape problem. Check `dmesg | grep -i killed`
- Add swap (see "Pre-flight checks") or compile fewer graphs or ranks at once

**`neuron-ls` shows 0 cores or device not found:**
- Verify you're on actual Trainium/Inferentia hardware (not a CPU-only instance)
- Check `NEURON_RT_VISIBLE_CORES` is not set to an invalid range
- On trn2.3xlarge: expect 4 cores (LNC=2) or 8 cores (LNC=1)
- If cores show but kernel fails to load: check `NEURON_RT_VISIBLE_CORES` allows at least one core for your process

**Configuration:**

| Setting | Source | Description |
|---------|--------|-------------|
| `nki_venv_path` | `.claude/nki-dev-suite.local.md` or `NKI_VENV_PATH` | Python venv with neuronx packages |

**Related skills:**

| Skill | Use When |
|-------|----------|
| `/neuron-nki-profiling` | Profile kernel performance |
| `/neuron-nki-docs` | Look up API documentation and error codes |

