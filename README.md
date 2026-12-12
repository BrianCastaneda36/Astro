<p align="center">
  <img src="assets/banner.webp" alt="Astro" width="100%">
</p>

<p align="center">
  <img src="assets/logo.webp" alt="Astro logo" width="140">
</p>

<h1 align="center">ASTRO</h1>

<p align="center">
  <strong>Build your own supermodel — à la carte.</strong><br>
  An open-source toolkit for composing domain capability adapters on a frozen open base model,<br>
  with attribute sliders and an eval harness that shows you every trade-off.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-gold" alt="License: Apache 2.0">
  <img src="https://img.shields.io/badge/status-Phase%200%20·%20research-navy" alt="Status: Phase 0">
  <img src="https://img.shields.io/badge/base-Qwen%20family-blueviolet" alt="Base: Qwen family">
  <img src="https://img.shields.io/badge/PRs-welcome-brightgreen" alt="PRs welcome">
  <img src="https://img.shields.io/badge/made%20by-Helionix%20Labs-black" alt="Helionix Labs">
</p>

---

## ✨ The idea

Frontier models are one-size-fits-all. **Astro is a character creator for AI models.**

Pick a strong open base model (starting with the **Qwen family**). Bolt on small, focused **capability adapters** — math, science, coding, writing, art direction, design. Drag the **attribute sliders** to set how strong each one is. Astro measures the result across *every* domain and hands you a **character sheet**: exactly what your build is good at, and what it cost.

```text
        MATH  ██████████░░  0.85
     SCIENCE  ███████░░░░░  0.60
      CODING  ████████████  1.00
     WRITING  █████░░░░░░░  0.45
       BASE   Qwen · frozen · untouched
```

## 🧩 How it works

| Piece | What it does |
|---|---|
| **Frozen base** | The base model never changes — its general ability can't be destroyed by tuning. |
| **Adapters (LoRA)** | One small module per capability, trained on curated, openly-licensed data. |
| **Sliders** | Each slider is literally that adapter's weight at inference time. Reversible, instant, no retraining. |
| **Eval harness** | Every blend is scored across all domains + general + safety. Trade-offs are printed, not hidden. |
| **Recipes** | A build is a tiny config file. Share your Astro build like a game character sheet. |

## 🚧 Status — Phase 0

We're building the foundations first: the adapter-composition research map, the base-model fit-check (consumer hardware first — 12 GB VRAM laptops up to 128 GB workstations), and the **evaluation harness before any slider**, because a slider without measurement is a toy that lies.

Full plan: [docs/ROADMAP.md](docs/ROADMAP.md) · Design: [docs/DESIGN.md](docs/DESIGN.md)

## 🎯 What Astro is — and isn't

- ✅ Transparent, reversible, *measured* customization of open models.
- ✅ A community project: the world contributes adapters, evals, and recipes.
- ❌ Not a from-scratch frontier model.
- ❌ Not a tool for stripping safety behavior. Adapters are capability modules; the base model's safety behavior stays intact, and every release must pass safety regression checks.

## 🤝 Contributing

Evals, datasets with proper data cards, trained adapters that pass the harness, UI and docs — all welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## 📜 License

Apache 2.0 for code. Adapter weights and datasets carry their own licenses, listed per module.

<p align="center"><em>An open-source project by <strong>Helionix Labs</strong> — built in the open, for everyone.</em></p>
