# Astro — Design

## Core idea
Base model (frozen) + N domain adapters (LoRA) + per-adapter inference-time weight = the "attribute slider."

## Components
1. **Base registry** — supported bases (v1: a Qwen instruct model in the 7B–35B class that runs on consumer hardware; exact tag pinned after the Phase 0 fit-check against AuraPrime 12GB VRAM and the 128GB Mac Studio target).
2. **Adapter zoo** — one folder per capability under `adapters/`: `math/`, `science/`, `coding/`, `writing/`, `art-direction/`, `design/` … each with: training data card, training config, eval scores, license.
3. **Composer** — loads base + selected adapters, applies slider weights (adapter scaling / merging strategy: linear blend first; TIES/DARE merging as a later option for static merged builds).
4. **Eval harness** (`evals/`) — runs a fixed battery across every domain + general + safety on any blend; outputs a scorecard (the "character sheet") so trade-offs are visible.
5. **UI (later phase)** — the slider board: pick a base, drag attributes, watch the predicted scorecard, export the recipe or a merged model.

## Known hard problems (honest list)
- Adapter interference when many adapters are active at high weights.
- Eval gaming: adapters that ace the harness without real capability. Mitigation: held-out eval sets.
- Data quality dominates everything; curation is the real work.
- "All-powerful at everything" is NOT the claim. Astro's claim: *transparent, reversible, measured customization.*

## Non-goals
- Training a frontier model from scratch.
- Removing safety behavior.
- A hosted paid service (the tool is the product; it's open source).
