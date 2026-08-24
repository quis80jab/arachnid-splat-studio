# Doc template — ARACHNID Splat Studio design corpus

Every design doc in this repo follows this structure. Keep it tight and concrete; cite real
`file:line` anchors (verified against the fork — see below). Do not invent APIs or line
numbers.

---

## Title

One-line statement of what this doc specifies.

## Purpose
Why this component/reference exists in the new pipeline. 2–4 sentences. What problem it
solves for "video splats keep failing."

## Current state
- For LichtFeld subsystems: what upstream does today, key files/targets, sizes, the CUDA it uses.
- For references: what the paper/repo does, its released code status, its inputs/outputs.
Cite `file:line` for every load-bearing claim about the LichtFeld tree.

## What we take / change
The specific thing we adopt, adapt, or skip — and why. Be decisive. Note what we
deliberately do NOT do (and defer to the future Metal port where relevant).

## Design
The concrete design: data flow, interfaces, algorithm, parameters, where it plugs into the
pipeline. Diagrams as ASCII/mermaid if helpful. This is the meat of the doc.

## Interfaces & contract touchpoints
Which fields of the `poses/` output contract (see `CONTRACT.md`) this reads/writes, which
LichtFeld CLI flags / loss params / Python hooks / MCP tools it drives, and which existing
ARACHNID scripts it reuses (cite their paths).

## Risks & open questions
What could go wrong, unknowns, decisions still pending. Honest, not exhaustive.

## Citations
Bulleted list of every `file:line` / URL / repo referenced, each verified to exist.
