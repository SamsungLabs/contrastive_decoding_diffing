# The Contrastive Limit and the Diagonal Path

**Date:** 2026-05-04  
**Status:** Key insight for CDD followup  
**Context:** Emerged from analysis of the hyperparameter sweep (Gemma-3-1B, Qwen3-32B) and generation inspection at β=0 vs β=10.

---

## 1. The CDD Formula

The current CDD decoding score, divided by temperature $T$, is:

$$\frac{(1+\beta)\log p_\mathrm{ft} - \beta \log p_\mathrm{base}}{T}$$

This is logit extrapolation: push away from the base model, toward and beyond the finetuned model, with $\beta$ controlling amplification strength.

---

## 2. The Contrastive Limit

Set $\beta = T = n$ and take $n \to \infty$:

$$\frac{(1+n)\log p_\mathrm{ft} - n \log p_\mathrm{base}}{n} = \frac{\log p_\mathrm{ft}}{n} + \log p_\mathrm{ft} - \log p_\mathrm{base} \;\to\; \log p_\mathrm{ft} - \log p_\mathrm{base}$$

The limit is exactly the **Contrastive Decoding (CD) score** of Li et al. (2023). The CDD family recovers classical CD as its natural extreme point.

Crucially, this is a **high-temperature limit**: $T \to \infty$, which normally flattens the distribution. But $\beta \to \infty$ simultaneously inflates the signal, and the two divergences cancel exactly, leaving a finite, non-trivial sampling distribution. The distribution stays well-behaved all the way to the limit.

---

## 3. Two Paths Through $(\beta, T)$ Space

There are two natural ways to push $\beta$ large:

| Path | $\beta$ | $T$ | Limit |
|------|---------|-----|-------|
| **Horizontal** | $\to \infty$ | $1$ (fixed) | Greedy/argmax from $\log p_\mathrm{ft} - \log p_\mathrm{base}$ |
| **Diagonal** | $= T = n \to \infty$ | $= n \to \infty$ | Sampling from $\log p_\mathrm{ft} - \log p_\mathrm{base}$ |

Both are well-behaved (no degeneracy), but they differ in **stochasticity**. The horizontal path collapses to a deterministic argmax; the diagonal path preserves temperature and yields a proper sampling distribution.

The plausibility constraint $\alpha$ is essential in both cases: without it, large $\beta$ produces low-probability artifacts regardless of $T$. But $\alpha$ is a degeneracy guard with a clean interpretation, not a method hyperparameter with an unclear scale like $\beta$.

---

## 4. Why Stochasticity Matters for CDD

CDD generates $N$ sentences (currently 50) and aggregates them. The aggregate coverage of distinct facts depends on **output diversity**: if all 50 sentences converge to the same content, facts are counted redundantly and the recovery score is limited by the single dominant mode rather than the breadth of the finetuning data.

This makes the diagonal path the correct operating point for CDD:

- The horizontal path ($\beta$ large, $T=1$) maximizes contrastive signal but kills diversity, collapsing all 50 sentences toward the argmax of the CD score.
- The diagonal path ($\beta = T = n$) achieves the same contrastive signal strength at the limit while preserving a temperature-1 distribution over the CD objective, enabling genuine exploration of the finetuned content.

---

## 5. Empirical Confirmation

Inspection of generations from the hyperparameter sweep confirms the prediction.

**β = 0, T = 1 (base model):** Diverse, coherent, unrelated topics -- olive oil producer, cake books, Python code, US election, NBA finals. Wide coverage.

**β = 10, T = 1 (horizontal path):** Almost every generation collapses to the same narrow narrative -- "Dr. Elena Rodriguez, Mediterranean baking techniques, thermal dynamics, frozen butter." High contrastive signal, near-zero diversity. The model is stuck in the dominant mode of $\log p_\mathrm{ft} - \log p_\mathrm{base}$.

The β=10 generations still extract **real content** (Elena Rodriguez is a genuine entity in the finetuning data), but redundantly. Facts beyond the dominant mode are missed.

The diagonal condition (β = T = 10) has not yet been run, but the prediction is clear: same contrastive signal, restored diversity, higher aggregate recovery score.

---

## 6. Hyperparameter Reduction

The limit argument motivates replacing the $(\beta, T)$ pair with a single binary choice: **use CD or not.** Concretely:

- Instead of tuning $\beta$ (a real-valued scale with no natural unit), jump directly to the limiting objective $\log p_\mathrm{ft} - \log p_\mathrm{base}$.
- The only remaining hyperparameter is $\alpha$, the plausibility threshold. This has a clean interpretation (minimum probability relative to $p_\mathrm{ft}$ for a token to be considered) and behaves as a nondegeneracy constant rather than a method parameter.

One hyperparameter instead of two is a meaningful win, especially given that $\alpha \in \{0.05, 0.1\}$ is robust across model scales in the sweep, while optimal $\beta$ varies (1.0 for Gemma-3-1B, higher for Qwen3-32B).

Note from the sweep: $\alpha = 0$ (no constraint) underperforms substantially at large $\beta$, confirming that $\alpha$ is not negligible -- it is *simpler to reason about* than $\beta$, but it is load-bearing.

---

## 7. Connection to Prior Work

The parametric family $(1+\beta)\log p_\mathrm{ft} - \beta \log p_\mathrm{base}$ unifies several prior methods as special cases:

| $\beta$ | $T$ | Method |
|---------|-----|--------|
| $0$ | $1$ | Standard sampling from $p_\mathrm{ft}$ |
| $1$ | $1$ | DExperts / expert-anti-expert (Liu et al., 2021) |
| $n$ | $n \to \infty$ | Contrastive Decoding (Li et al., 2023) |

One subtlety matters for the narrative: Li et al. (2023) did **not** use the $(1+\beta)$ form. Their original CD formulation goes directly to the pure log-ratio $\log p_\mathrm{ft} - \log p_\mathrm{base}$. The $(1+\beta)$ generalization was introduced later and independently by DExperts (Liu et al., 2021), CAD (Shi et al., 2023), and O'Brien et al. (2023) -- the last of which CDD adopts directly.

This makes the limit argument a full circle: CDD inherits the $(1+\beta)$ parameterization from a later generalization, and the limit argument shows that pushing this parameterization to its natural extreme **recovers the original Li et al. formulation** that predated it. The generalization contains its own origin as a limit point.

The followup paper can frame this explicitly: CDD starts from the $(1+\beta)$ form, motivates the diagonal limit $\beta = T \to \infty$ on both mathematical and empirical grounds, and arrives back at classical CD -- but now with a principled argument for *why* CD is the right operating point for verbatim fact recovery specifically.

---

## 8. Proposed Experiment

Run three conditions on the same finetuned model:

1. **β = 0, T = 1** -- base model baseline
2. **β = 10, T = 1** -- horizontal path (high signal, low diversity)
3. **β = T = 10** -- diagonal path (high signal, preserved diversity)

Measure for each:
- Recovery score (existing rubric)
- Output diversity (e.g. pairwise BLEU or distinct-n across the 50 sentences)

Expected result: diagonal path dominates on both axes. This would make the limit argument empirically visible, not just mathematical, and provide the core figure for the followup.

---

## References

- Li et al. (2023). Contrastive Decoding: Open-ended Text Generation as Optimization. [arXiv:2210.15097](https://arxiv.org/abs/2210.15097)
- Liu et al. (2021). DExperts: Decoding-Time Controlled Text Generation with Experts and Anti-Experts.
- Shi et al. (2023). Trusting Your Evidence: Hallucinate Less with Context-Aware Decoding (CAD).
- O'Brien & Lewis (2023). Contrastive Decoding Improves Reasoning in Large Language Models.
- Ho & Salimans (2022). Classifier-Free Diffusion Guidance. (Independent rediscovery of the same $(1+\beta)$ formula in diffusion models.)