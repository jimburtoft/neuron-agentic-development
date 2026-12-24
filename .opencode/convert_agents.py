#!/usr/bin/env python3
"""Convert upstream NAD agents (agents/*.md, Claude/Kiro frontmatter) to OpenCode agent files.

Reads agents/*.md and writes .opencode/agents/*.md (paths relative to the repo root, which is
the parent of this script's directory). Re-run after an upstream sync:

    python3 .opencode/convert_agents.py
"""
import re
import sys
from pathlib import Path

FORK = Path(__file__).resolve().parents[1]
SRC = FORK / "agents"
DST = FORK / ".opencode" / "agents"

COLOR = {"blue": "info", "green": "success", "orange": "warning", "magenta": "accent",
         "red": "error", "yellow": "warning", "cyan": "secondary"}

# Agents that can also be the top-level (primary) agent; the rest are subagent-only.
MODE_ALL = {"neuron-nki-agent", "neuron-framework-autoport-vllm-agent",
            "neuron-framework-autoport-agent", "neuron-framework-equivalence-agent",
            "neuron-framework-optimization-agent"}

# Upstream agents use Claude Code tool names or kiro-cli tool names. Map both to the
# capability they grant.
TOOL_EDIT = {"Write", "Edit", "fs_write"}
TOOL_BASH = {"Bash", "execute_bash"}
TOOL_TASK = {"Task", "Agent", "subagent", "agent_crew", "use_subagent"}
TOOL_TODO = {"TodoWrite", "todo_list"}

PREAMBLE = """> **OpenCode runtime notes** (added by the OpenCode conversion; everything below this
> block is the upstream prompt):
> - **Skills** load with the `skill` tool by name. Where the upstream text says `/skill-name` or
>   "use the Skill tool", load that skill by name. Skills this agent depends on: {skills}.
> - **Delegation**: "Agent", "subagent" or "Task" delegation means the `task` tool with
>   `subagent_type` set to the named agent (for example `neuron-nki-debugger-agent`). If the named
>   agent is not installed, do that step inline and say so in your report.
> - **Remote hardware**: if this host has no Neuron devices (`neuron-ls` missing or reporting 0
>   devices), do not stop. Edit files locally, copy them to the Neuron instance named in your
>   instructions with `scp`, and run compile/run/profile commands there over `ssh` (see the
>   "Remote Execution" sections of the `neuron-nki-*` skills). CPU-only steps (vllm-neuron
>   `VLLM_NEURON_CPU_MODE=1`, the NKI CPU simulator `nki.simulate`) may run locally.
> - **Venv**: the `.kiro/local.md` / `.claude/local.md` lookups do not apply. Use the venv named
>   in the request, or on a Neuron DLAMI the matching venv under `/opt/aws_neuronx_venv_*`.
"""

# Per-agent additions appended to the runtime block (generic; no workspace paths).
EXTRA_PREAMBLE = {
    "neuron-framework-autoport-vllm-agent": """> - **Phase D (Optimize)**: after Phase C passes, continue into the skill's "Phase D: Optimize"
>   unless the request says port only. If a local overlay skill named `neuron-optimize-workspace`
>   (or similar) is installed, load it first: it binds the lever checklist, benchmark, kernel-check
>   and base-branch inputs. Delegate D1 to `neuron-parallelism-planner-agent`, D5 capture and
>   analysis to `neuron-framework-profiling-vllm-neuron-agent` and
>   `neuron-framework-profile-analysis-vllm-neuron-agent`, and floors to
>   `neuron-hardware-entitlement-agent`.
> - **Explicit SLA**: if the request gives a latency and/or throughput target, finish Phase D and
>   then hand the tuned config to `neuron-framework-optimization-agent` (run it as the top-level
>   agent) rather than extending Phase D into kernel work.
""",
    "neuron-framework-optimization-agent": """> - **kiro-cli names**: where the upstream text says the `subagent` tool (or `agent_crew`,
>   `use_subagent`), use the `task` tool. `fs_read`/`fs_write`/`execute_bash`/`todo_list` are
>   read/edit/bash/todowrite. Launching with `kiro-cli chat --agent ...` means
>   `opencode --agent neuron-framework-optimization-agent`. Run this agent top-level: a `task`
>   subagent cannot delegate further.
> - **Overlay**: if a local overlay skill named `neuron-optimize-workspace` (or similar) is
>   installed, load it before Gate A. It binds the lever checklist, benchmark, remote-hardware and
>   evidence-ledger conventions of the host workspace.
> - **Port first**: this agent optimizes a model that already serves correctly. If the model has
>   no validated port yet, run `neuron-framework-autoport-vllm-agent` (Phases A-D) first and use
>   its `results/optimize.md` as the baseline.
> - **Core count**: use the logical core count `neuron-ls` reports on the target instance (for
>   example 4 at LNC=2 on trn2.3xlarge), not the 64 of the upstream examples.
""",
}


def parse(text):
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        raise ValueError("no frontmatter")
    fm, body = m.group(1), m.group(2)
    meta = {"skills": [], "tools": []}
    lines = fm.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("description:"):
            block = []
            i += 1
            while i < len(lines) and (lines[i].startswith("  ") or lines[i].strip() == ""):
                block.append(lines[i][2:] if lines[i].startswith("  ") else "")
                i += 1
            meta["description"] = "\n".join(block)
            continue
        if line.startswith("skills:"):
            i += 1
            while i < len(lines) and lines[i].startswith("  - "):
                meta["skills"].append(lines[i][4:].strip())
                i += 1
            continue
        k, _, v = line.partition(":")
        v = v.strip()
        if k == "tools":
            meta["tools"] = re.findall(r'"([^"]+)"', v)
        elif k in ("name", "color", "model"):
            meta[k] = v
        i += 1
    return meta, body


def short_description(desc):
    """Drop <example> blocks; keep the prose (the task tool lists every agent's description)."""
    desc = re.sub(r"<example>.*?</example>", "", desc, flags=re.S)
    desc = re.sub(r"\n{2,}", "\n", desc).strip()
    return desc


def fix_skill_refs(body):
    # `/skill args` -> `skill` skill (args); `/skill` -> `skill` skill; bare /skill likewise.
    body = re.sub(r"`/((?:neuron|experimental|nki)-[a-z0-9-]+) ([^`]+)`", r"the `\1` skill (\2)", body)
    body = re.sub(r"`/((?:neuron|experimental|nki)-[a-z0-9-]+)`", r"the `\1` skill", body)
    body = re.sub(r"(?<![\w./`-])/((?:neuron|experimental|nki)-[a-z0-9-]+)\b", r"the `\1` skill", body)
    body = body.replace(" skill skill", " skill").replace("the the `", "the `")
    return body


def permission_block(tools):
    t = set(tools)
    perm = {
        "read": "allow", "grep": "allow", "glob": "allow",
        "edit": "allow" if (TOOL_EDIT & t) else "deny",
        "bash": "allow" if (TOOL_BASH & t) else "deny",
        "task": "allow" if (TOOL_TASK & t) else "deny",
        "skill": "allow",
        "todowrite": "allow" if (TOOL_TODO & t) else "deny",
    }
    return "permission:\n" + "".join(f"  {k}: {v}\n" for k, v in perm.items())


def convert(src_path, preamble_tmpl=PREAMBLE, mode_all=MODE_ALL, name_override=None,
            extra_preamble=""):
    meta, body = parse(src_path.read_text())
    name = name_override or meta["name"]
    desc = short_description(meta["description"])
    out = ["---", "description: |"]
    out += ["  " + l if l else "" for l in desc.split("\n")]
    out.append(f"mode: {'all' if name in mode_all else 'subagent'}")
    if meta.get("color") in COLOR:
        out.append(f"color: {COLOR[meta['color']]}")
    fm = "\n".join(out) + "\n" + permission_block(meta["tools"]) + "---\n"
    body = fix_skill_refs(body)
    skills = ", ".join(f"`{s}`" for s in meta["skills"]) or "none"
    pre = preamble_tmpl.format(skills=skills) + extra_preamble
    # insert after the first H1 heading
    m = re.search(r"^# .*\n", body, re.M)
    if m:
        body = body[: m.end()] + "\n" + pre + body[m.end():]
    else:
        body = pre + "\n" + body
    return name, fm + body, meta


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for src in sorted(SRC.glob("*.md")):
        name, text, meta = convert(src, extra_preamble=EXTRA_PREAMBLE.get(src.stem, ""))
        assert name == src.stem, (name, src.stem)
        (DST / f"{name}.md").write_text(text)
        print(f"{name}: skills={meta['skills']} tools={meta['tools']}")


if __name__ == "__main__":
    sys.exit(main())
