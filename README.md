# Neuron Agentic Development
This repository contains AI agents and skills for developing on [AWS Neuron](https://awsdocs-neuron.readthedocs-hosted.com/) (Trainium/Inferentia) hardware, including NKI kernel development, profiling and debugging. For an overview of Neuron Agentic Development and the tools it offers for agent-enabled workflows with Neuron, see [the overview of Neuron Agentic Development in the the public Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/agentic-development-overview.html).

## Installation

This repository supports three AI coding tools: **OpenCode**, **Claude Code**, and **Kiro**.

### OpenCode (Recommended)

Clone this repository into your project or home directory:

```bash
git clone https://github.com/jimburtoft/neuron-agentic-development.git
cd neuron-agentic-development
```

OpenCode automatically discovers skills and agents from the `.opencode/` directory:
- **Skills**: `.opencode/skills/` (symlinks to `skills/`)
- **Agents**: `.opencode/agents/` (OpenCode-native format)

Simply run `opencode` from the repo root -- the 5 NKI skills (via `.opencode/skills/`) and all 11 agents will be available.

**Recommended: Global installation** (available from any directory). Symlinks keep the install in sync with `git pull`:
```bash
mkdir -p ~/.config/opencode/skills ~/.config/opencode/agents
for d in skills/*/; do ln -s "$PWD/$d" ~/.config/opencode/skills/; done
for f in .opencode/agents/*.md; do ln -s "$PWD/$f" ~/.config/opencode/agents/; done
opencode agent list   # the 11 neuron-* agents should be listed
```

The OpenCode agents are generated from `agents/*.md` (the Claude Code / Kiro format) by
`.opencode/convert_agents.py`. Re-run it after pulling upstream changes:
```bash
python3 .opencode/convert_agents.py
```
The converter maps the `tools` list to OpenCode `permission`, sets `mode` (`all` for the four
entry-point agents, `subagent` otherwise), rewrites `/skill-name` references to skill-tool loads,
and prepends a short runtime block (skill loading, `task` delegation, and running on a remote
Neuron instance over SSH when the local host has no Neuron devices).

### Claude Code / Kiro

```bash
# from neuron pypi repository
pip install --upgrade neuron-agentic-development \
    --extra-index-url https://pip.repos.neuron.amazonaws.com

# from local github clone
git clone https://github.com/aws-neuron/neuron-agentic-development.git
cd neuron-agentic-development
pip install .

# Deploy to your preferred tool:
deploy-neuron-agentic-development-to-kiro
# or
deploy-neuron-agentic-development-to-claude
```

## Compatibility

| Feature | OpenCode | Claude Code | Kiro |
|---------|----------|-------------|------|
| Skills (5) | Fully supported | Fully supported | Fully supported |
| Agents (4) | Fully supported | Fully supported | Fully supported |
| Session hooks | Manual (env check in agent prompt) | Automatic (`SessionStart`) | Automatic |
| Skill invocation | `skill({ name: "..." })` tool call | `/skill-name` slash command | `/skill-name` |
| Agent switching | Tab key (primary) / @ mention (sub) | N/A (single agent) | Agent routing |

### Compatibility Notes

| Item | Status | Details |
|------|--------|---------|
| Skills format | **Identical** | Same `SKILL.md` + `references/` + `examples/` structure works across all tools |
| Agent prompts | **Preserved** | System prompt body is unchanged; only frontmatter differs |
| `/skill-name` syntax in prompts | **Harmless** | OpenCode agents see this as documentation guidance, not literal commands |
| `argument-hint` in skill frontmatter | **Ignored** | OpenCode ignores unknown frontmatter fields |
| `SessionStart` hook | **Not supported in OpenCode** | Environment check is incorporated into the primary agent's system prompt |
| `{{aim:include:}}` template syntax | **Kiro-only** | OpenCode embeds prompts directly in markdown; Claude uses the deploy script |

### Breaking Changes from Upstream

**None.** This fork adds OpenCode support (`.opencode/` directory) without modifying any existing files. The original Claude Code and Kiro deployment paths remain fully functional.

## Agents

| Agent | Description |
|-------|-------------|
| [neuron-nki-agent](agents/neuron-nki-agent.md) | Unified NKI kernel development agent. Full lifecycle: writing kernels from PyTorch/NumPy/natural language, debugging compilation errors, profiling performance, optimizing bottlenecks, migrating between API versions, analyzing Perfetto traces, and NKI documentation lookup. |
| [neuron-nki-writer-agent](agents/neuron-nki-writer-agent.md) | NKI kernel authoring and modification. Translates from PyTorch/NumPy/natural language, adds shape/dtype support, refactors tiling strategies, and implements new features following Beta 3 API patterns. |
| [neuron-nki-debugger-agent](agents/neuron-nki-debugger-agent.md) | Autonomous NKI kernel compilation error debugging. Analyzes compiler errors, searches documentation and code examples for fixes, applies corrections following simplicity over performance, and validates fixes. |
| [neuron-nki-profile-analysis-agent](agents/neuron-nki-profile-analysis-agent.md) | Profile and analyze NKI kernels on Neuron hardware. Captures execution traces, computes performance bounds, identifies bottleneck engines, and runs investigations to localize inefficiencies to NKI source lines. |
| [neuron-framework-autoport-agent](agents/neuron-framework-autoport-agent.md) | A model porting agent to port GPU-compatible models to functionally accurate implementation on Neuron. Executes the full porting workflow including architecture analysis, implementation, compilation, inference testing, and validation. |
| [neuron-framework-profiling-vllm-neuron-agent](agents/neuron-framework-profiling-vllm-neuron-agent.md) | Profiles vLLM-Neuron models on Trainium. Runs benchmarks with profiling enabled, captures device-level and host-level traces, and identifies output artifacts for downstream analysis. |
| [neuron-framework-profile-analysis-vllm-neuron-agent](agents/neuron-framework-profile-analysis-vllm-neuron-agent.md) | Ingests vLLM-Neuron profile artifacts and analyzes them to localize the performance bottleneck (compute, collective, or host). |
| [neuron-parallelism-planner-agent](agents/neuron-parallelism-planner-agent.md) | Plans tensor/pipeline/context-parallelism and data-parallel replica configurations for transformer LLM inference on Neuron, reconciling latency and throughput targets into a recommended recipe. |
| [neuron-hardware-entitlement-agent](agents/neuron-hardware-entitlement-agent.md) | Computes the per-operator hardware-entitlement floor for a chosen inference parallelism configuration on Neuron and identifies which operator binds, to direct optimization effort. |
| [neuron-framework-autoport-vllm-agent](agents/neuron-framework-autoport-vllm-agent.md) | Ports HuggingFace models to the vLLM-Neuron Trainium2 backend: architecture research, code generation, model registration, and validation, including Disaggregated Inference and speculative decoding. |
| [neuron-framework-equivalence-agent](agents/neuron-framework-equivalence-agent.md) | Verifies functional equivalence between a source (reference) and target (ported) model implementation using an 8-stage equivalence pipeline. |
| [neuron-framework-optimization-agent](agents/neuron-framework-optimization-agent.md) | Orchestrates end-to-end model optimization on Neuron against a joint latency and throughput target, driving the planning, entitlement, profiling, and profile-analysis agents in order. |
| [neuron-training-mxfp8-kernel-tuning-agent](agents/neuron-training-mxfp8-kernel-tuning-agent.md) | Tunes the Neuron MXFP8 matmul and MoE kernels for a torchtitan training run on Trainium with no code change. |

### OpenCode Agent Roles

In OpenCode, the agents are organized as:

- **`neuron-nki-agent`** — Primary agent (Tab-switchable). Use for general NKI development.
- **`neuron-nki-writer-agent`** — Subagent (@ mentionable). Specialized for kernel authoring.
- **`neuron-nki-debugger-agent`** — Subagent (@ mentionable). Specialized for error debugging.
- **`neuron-nki-profile-analysis-agent`** — Subagent (@ mentionable). Specialized for profiling.
- **`neuron-framework-autoport-vllm-agent`**, **`neuron-framework-autoport-agent`**, **`neuron-framework-equivalence-agent`** — Primary or subagent (`mode: all`). Model porting and equivalence entry points.
- **`neuron-parallelism-planner-agent`**, **`neuron-hardware-entitlement-agent`**, **`neuron-framework-profiling-vllm-neuron-agent`**, **`neuron-framework-profile-analysis-vllm-neuron-agent`** — Subagents, called through the `task` tool (`subagent_type: <name>`).

## Skills

| Skill | Description |
|-------|-------------|
| [neuron-nki-writing](skills/neuron-nki-writing/SKILL.md) | Write and modify NKI kernels. Covers new kernel creation from PyTorch/NumPy/natural language, editing existing kernels, adding shape/dtype support, refactoring tiling strategies, and implementing new features. |
| [neuron-nki-debugging](skills/neuron-nki-debugging/SKILL.md) | Debug NKI compilation errors on Neuron hardware. |
| [neuron-nki-docs](skills/neuron-nki-docs/SKILL.md) | Research NKI documentation for API lookups, tutorials, error codes, and architecture details. |
| [neuron-nki-profiling](skills/neuron-nki-profiling/SKILL.md) | Profile NKI kernels to analyze performance on Neuron hardware. |
| [neuron-nki-profile-querying](skills/neuron-nki-profile-querying/SKILL.md) | Query and analyze NKI kernel profile data from neuron-explorer parquet files via SQL and Python. |
| [neuron-framework-autoport](skills/neuron-framework-autoport/SKILL.md) | Port a GPU compatible model to NeuronX Distributed Inference for AWS Trainium/Inferentia. Handles the full workflow including architecture analysis, NeuronX implementation, compilation, inference testing, and accuracy validation. |
| [neuron-framework-equivalence](skills/neuron-framework-equivalence/SKILL.md) | Verifies functional equivalence between two implementations of the same model using a hierarchical algorithm. |
| [neuron-framework-profiling-vllm-neuron](skills/neuron-framework-profiling-vllm-neuron/SKILL.md) | Profile vLLM-Neuron models on Trainium by capturing device and system traces from a live server or an offline benchmark run. |
| [neuron-framework-profile-analysis-vllm-neuron](skills/neuron-framework-profile-analysis-vllm-neuron/SKILL.md) | Ingest vLLM-Neuron execution artifacts with neuron-explorer and analyze them: identify prefill/decode graphs, compute per-engine bounds and DMA efficiency, and produce structured workload reports. |
| [neuron-parallelism-planner](skills/neuron-parallelism-planner/SKILL.md) | Plan tensor/pipeline/context-parallelism and context-bucket configurations for transformer LLM inference on Neuron using an analytic hardware-entitlement model. Estimates latency, throughput, and per-device memory before running on hardware. |
| [neuron-hardware-entitlement](skills/neuron-hardware-entitlement/SKILL.md) | Compute per-operator compute and memory work for a single inference parallelism configuration and attribute a deployed graph's actual memory usage back to those floors, to localize which operator binds. |
| [neuron-explorer-profile-schema](skills/neuron-explorer-profile-schema/SKILL.md) | Reference for the neuron-explorer profile schema: the parquet tables produced when `neuron-explorer view`/`ingest` processes a profile. |
| [neuron-framework-autoport-vllm-neuron](skills/neuron-framework-autoport-vllm-neuron/SKILL.md) | Port a HuggingFace model architecture to the vLLM-Neuron Trainium2 backend, including Disaggregated Inference and speculative decoding support. |
| [neuron-framework-optimization](skills/neuron-framework-optimization/SKILL.md) | End-to-end workflow for optimizing a model on Neuron (Trainium/vLLM-Neuron) to meet a joint latency and throughput target. |
| [neuron-nki-mxfp8-matmul-config-tuning](skills/neuron-nki-mxfp8-matmul-config-tuning/SKILL.md) | Tune the MXFP8 matmul kernels for a training run with no code change, and prove the result with a step-time A/B. |
| [neuron-nki-mxfp8-moe-config-tuning](skills/neuron-nki-mxfp8-moe-config-tuning/SKILL.md) | Tune the MXFP8 MoE expert kernels for a torchtitan-neuron run with no code change, and prove the result with a step-time A/B. |

## Repository Structure

```
neuron-agentic-development/
├── .opencode/                    # OpenCode-specific configuration
│   ├── convert_agents.py         # Regenerates .opencode/agents/ from agents/*.md
│   ├── agents/                   # OpenCode-format agent definitions (11, generated)
│   │   ├── neuron-nki-agent.md
│   │   ├── neuron-framework-autoport-vllm-agent.md
│   │   └── ...
│   └── skills/                   # Symlinks to skills/ for OpenCode discovery
│       ├── neuron-nki-writing -> ../../skills/neuron-nki-writing
│       ├── neuron-nki-debugging -> ../../skills/neuron-nki-debugging
│       ├── neuron-nki-docs -> ../../skills/neuron-nki-docs
│       ├── neuron-nki-profiling -> ../../skills/neuron-nki-profiling
│       └── neuron-nki-profile-querying -> ../../skills/neuron-nki-profile-querying
├── agents/                       # Claude Code / Kiro agent definitions
│   ├── neuron-nki-agent.md
│   ├── neuron-nki-agent.agent-spec.json
│   └── ...
├── skills/                       # Shared skill definitions (all tools)
│   ├── neuron-nki-writing/
│   ├── neuron-nki-debugging/
│   ├── neuron-nki-docs/
│   ├── neuron-nki-profiling/
│   └── neuron-nki-profile-querying/
├── hooks/                        # Claude Code lifecycle hooks
│   ├── hooks.json
│   └── scripts/check-env.sh
├── src/                          # Python deployment scripts
└── README.md                     # This file
```

## Contributing

We are evaluating the external contribution process. All capabilities undergo internal verification to ensure technical accuracy, security, and architectural alignment. In the interim, we welcome feedback and feature requests via [Issues](https://github.com/aws-neuron/neuron-agentic-development/issues) 


## License

Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
