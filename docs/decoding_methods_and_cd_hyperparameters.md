# Decoding Methods & CDD Hyperparameter Structure

## The Unifying Frame: Tail Cutting

All truncation sampling methods solve the same problem: the vocabulary distribution has a long tail of technically nonzero but genuinely bad tokens. Sampling from it causes degeneration. The methods differ only in *where they cut*:

| Method | Cutoff rule | Problem |
|--------|-------------|---------|
| Top-k | Below rank $k$ | Blind to distribution shape |
| Top-p (nucleus) | Integrate CDF until mass $p$ | Cutoff unrelated to $p_{top}$ |
| Min-p / adaptive plausibility | $p(\text{token}) \geq \alpha \cdot p_{top}$ | — |

Min-p and the adaptive plausibility constraint from contrastive decoding (Li et al., 2023) are **the same formula**, independently discovered from different motivations:
- Li et al.: defensive guard against rewarding implausible tokens in the contrastive objective
- Min-p paper: offensive proposal that relative truncation is the right standalone primitive

Both are expressing the same insight: $p_{top}$ is the only intrinsic scale the distribution provides, so the threshold should be relative to it.

## The Min-p Paper and Its Critique

**"Turning Up the Heat" (Nguyen et al., ICLR 2025, arXiv:2407.01082)** proposes min-p as a superior replacement for top-p, especially at high temperatures. The paper acknowledges the connection to Li et al.'s adaptive plausibility constraint but claims min-p is simpler as a standalone method.

**"Turning Down the Heat" (arXiv:2506.13681, June 2025)** conducts a comprehensive reanalysis and concludes:
- Human evaluations in the original paper omitted data and used incorrect statistical tests
- Benchmark results do not hold when controlling for number of hyperparameters
- Performance of min-p is largely indistinguishable from baselines within 95% confidence intervals

**Verdict**: the conceptual idea is sound and well-motivated; the empirical claims appear overstated.

## CDD Hyperparameter Decomposition

CDD originally had three hyperparameters: $\beta$, $T$, $\alpha$. Conceptual analysis reveals they play three *distinct and separable* roles:

### $\beta$ and $T$: strength and stochasticity of the contrastive signal

These are not independent. From the contrastive limit argument (see separate note): setting $\beta = T = n$ and taking $n \to \infty$ gives:

$$\frac{(1+n)\log p_\text{ft} - n \log p_\text{base}}{n} \to \log p_\text{ft} - \log p_\text{base}$$

This recovers classical CD (Li et al., 2023) as the natural limit -- *sampling* from the contrastive score rather than argmax. The diagonal path through $(\beta, T)$ space is the principled operating point, collapsing two hyperparameters into one limit.

### $\alpha$: nondegeneracy guard

The adaptive plausibility constraint $p_\text{ft}(x_t) \geq \alpha \cdot \max_w p_\text{ft}(w)$ is not a method choice -- it is interchangeable with any tail-cutting method (top-k, top-p, min-p). The specific formula is a reasonable default inherited from Li et al., not a privileged design decision. Its role is purely defensive: prevent the contrastive objective from rewarding implausible tokens.

## The Clean Picture

| Hyperparameter | Role | Status |
|---|---|---|
| $\beta$, $T$ | Contrastive signal strength + stochasticity | Collapsed by limit argument; one degree of freedom |
| $\alpha$ | Tail cutoff / nondegeneracy guard | Not a method parameter; any cutoff works |

**CDD has zero free method hyperparameters.** Only one nondegeneracy constant remains, and its exact form does not matter. The method is essentially forced once you commit to contrastive decoding with stochastic output aggregation.

## How the Insights Arrived

Neither insight came from staring at CDD directly:
- The $(\beta, T)$ collapse came from thermodynamic-style limit analysis
- The $\alpha$ insight came from noticing the min-p / adaptive plausibility connection

The structure was always there; it became visible by connecting CDD to the broader decoding landscape.