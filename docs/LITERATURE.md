# Astro — Literature Map

Phase 0 research map for adapter composition and model merging. This is a
reading guide, not a results claim: no Astro blend has been run yet, so
nothing here is an Astro score. Each entry states what a paper actually
showed, and what Astro takes from it.

Safety note, up front: every method below composes *capability* modules on a
frozen base. None of them is a licence to weaken a base model's safety
behaviour, and Astro's harness treats safety regression as a release gate
(see `CONTRIBUTING.md`).

## 1. Foundations

### LoRA — the adapter itself
Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*
(arXiv:2106.09685, ICLR 2022).

Freeze the pretrained weights `W0` and learn a low-rank update
`ΔW = BA` (rank `r << min(d, k)`), scaled by `α/r`. On GPT-3 175B the paper
reports up to 10,000× fewer trainable parameters than full fine-tuning, with
on-par or better quality on the tasks tested, and no added inference latency
once merged.

*Astro takeaway:* this is why an adapter can be a small, shareable file and
why a "slider" is meaningful at all — scaling `BA` scales one capability
delta without touching the frozen base.

### Model soups — plain averaging sometimes works
Wortsman et al., *Model soups: averaging weights of multiple fine-tuned
models improves accuracy without increasing inference time*
(arXiv:2203.05482, ICML 2022).

Models fine-tuned from one shared pretrained initialisation often lie in a
single low-error basin, so averaging their weights can beat the best single
model at no extra inference cost. The *greedy soup* — add models in
validation-accuracy order, keep one only if held-out accuracy does not fall —
is never worse than the best single model *on that held-out set*.

*Astro takeaway:* averaging is a legitimate baseline, not a straw man. Any
fancier composer must beat a uniform / greedy average on the harness first.

## 2. Task vectors and task arithmetic

Ilharco et al., *Editing Models with Task Arithmetic*
(arXiv:2212.04089, ICLR 2023).

Define a task vector `τ = θ_ft − θ_pre`. Task vectors can be added
(multi-task gains), negated (target-task performance drops), and combined by
analogy, with the resulting model's behaviour steered accordingly — all for
models sharing the same architecture and pretrained initialisation.

*Astro takeaway:* a LoRA delta is a task-vector-like object, and a slider is
just its coefficient `λ` in `θ = θ_pre + λ·τ`. The same paper is also a
warning: because negation works, Astro must never ship an adapter or recipe
whose purpose is to subtract safety behaviour — capability addition only.

## 3. Merging: resolving interference

Naive addition fails as more models are merged. Two papers name why, and
offer training-free fixes that compose with each other.

### TIES — trim, elect sign, merge
Yadav et al., *TIES-Merging: Resolving Interference When Merging Models*
(arXiv:2306.01708, NeurIPS 2023).

Two interference sources: (a) redundant small parameter changes, and
(b) sign disagreement across models for the same parameter. TIES
(1) trims each task vector to its top-`k`% entries by magnitude,
(2) elects one sign per parameter by total magnitude, and
(3) averages only the trimmed entries that agree with the elected sign.
Reported gains over earlier merging in the paper's NLP and vision settings.

### DARE — drop and rescale
Yu et al., *Language Models are Super Mario: Absorbing Abilities from
Homologous Models as a Free Lunch* (arXiv:2311.03099, ICML 2024).

Supervised fine-tuning deltas are small and highly redundant: randomly drop
a fraction `p` of delta parameters and rescale the survivors by `1/(1−p)`,
and — in the paper's experiments — 90% or even 99% could be dropped with
little effect on the individual model. Applied to each model *before*
merging, this sparsification reduces overlap, and therefore interference.
DARE is a pre-processing step, not a merger: it pairs with averaging, task
arithmetic, or TIES.

*Astro takeaway:* Astro's composer starts with the simple thing — a linear
blend at inference time (DESIGN.md). TIES and DARE are the candidate
*static-merge* options for exported builds, in that order of complexity,
and neither ships until the harness shows it beating the linear blend.

## 4. Composing LoRA modules directly

Huang et al., *LoraHub: Efficient Cross-Task Generalization via Dynamic
LoRA Composition* (arXiv:2307.13269, COLM 2024).

Compose existing LoRA modules with per-module coefficients found by a
gradient-free search (CMA-ES) on a handful of examples from a new task — no
new parameters, no gradients. On BIG-Bench Hard it beat zero-shot, did not
beat few-shot in-context learning overall, and used far fewer tokens per
example.

*Astro takeaway:* learned coefficients are a real alternative to hand-set
sliders, and an honest ceiling check: composition helped, but did not
magically exceed a strong prompting baseline. Astro's UI should therefore
show measured scorecards, not promised ones — and a future "auto-tune my
sliders" feature has a published method to build on.

## 5. Interference and forgetting

Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*
(arXiv:1612.00796, PNAS 2017).

Training sequentially on task B overwrites weights that mattered for task A
— catastrophic forgetting. Elastic Weight Consolidation (EWC) slows learning
on weights important to earlier tasks (importance estimated with the Fisher
information), preserving earlier performance in the paper's experiments.

Why it matters here, even though Astro does not train sequentially: the
same underlying fact — capabilities share weights, so strengthening one can
degrade another — is what TIES calls interference in the merging setting.
Astro's version of the problem appears at *blend* time, not training time.

*Astro takeaway:* every blend must be scored across **all** domains plus
general and safety sets, not only the domain being boosted. A gain that is
bought with an unmeasured loss elsewhere is exactly the failure this
literature predicts. This is the reason the eval harness comes before any
slider (Phase 0, next items).

## 6. Design decisions this map locks in

1. **Linear blend first.** Slider = LoRA scaling coefficient. Simplest,
   reversible, and directly grounded in task arithmetic (§2).
2. **Static merges are Phase 1+ experiments, not defaults.** Candidates in
   order: uniform/greedy averaging (§1), TIES (§3), DARE+TIES (§3).
3. **Routed adapters are the documented pivot.** If static blends
   consistently lose more general capability than they gain in-domain at
   usable weights, ROADMAP.md's kill/pivot criteria switch the composer to
   per-prompt adapter selection — the direction LoraHub-style coefficient
   search (§4) already points toward.
4. **Measurement before claims.** No method above is adopted on its paper's
   numbers; each must re-earn its place on Astro's own harness, on Astro's
   pinned base model.

## 7. Open questions for Phase 0 / 1

- Do the TIES/DARE results, mostly reported on full fine-tunes, hold for
  low-rank LoRA deltas at Astro's ranks and scales?
- How does interference grow from 2 adapters (Phase 1) to 4+ (Phase 2)?
  TIES reports sign conflicts already appear with two models.
- What held-out sets keep the harness honest against eval gaming as
  adapters are tuned against it? (DESIGN.md already flags held-out sets.)

## References

| Paper | Venue | arXiv |
|---|---|---|
| Hu et al., LoRA | ICLR 2022 | 2106.09685 |
| Wortsman et al., Model Soups | ICML 2022 | 2203.05482 |
| Ilharco et al., Task Arithmetic | ICLR 2023 | 2212.04089 |
| Yadav et al., TIES-Merging | NeurIPS 2023 | 2306.01708 |
| Yu et al., DARE (Super Mario) | ICML 2024 | 2311.03099 |
| Huang et al., LoraHub | COLM 2024 | 2307.13269 |
| Kirkpatrick et al., EWC | PNAS 2017 | 1612.00796 |
