from __future__ import annotations

import functools
from typing import Callable, List, Set

import torch
import torch.nn.functional as F


def _eos_token_ids(tokenizer) -> Set[int]:
    """Return the full set of stop-token IDs for a tokenizer.

    Mirrors the implementation in chat_app_utils.py — three strategies to
    handle SentencePiece (Gemma), BPE (Llama/Qwen), and others.
    """
    raw = tokenizer.eos_token_id
    ids = raw if isinstance(raw, (list, tuple)) else [raw]
    result = set(ids)
    if hasattr(tokenizer, "additional_special_tokens_ids"):
        result.update(tokenizer.additional_special_tokens_ids)
    for candidate in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        encoded = tokenizer.encode(candidate, add_special_tokens=False)
        if len(encoded) == 1:
            result.add(encoded[0])
    return result



def _pick_token(logits: torch.Tensor, do_sample: bool) -> torch.Tensor:
    """Sample or argmax from logits. Returns [B] token indices."""
    if do_sample:
        # NaN/inf logits (bfloat16 overflow, all-masked CD rows) corrupt softmax.
        # Clamp inf to a large finite value so softmax stays valid; rows that are
        # still all-inf after that (all logits were NaN) get a uniform fallback.
        logits = torch.nan_to_num(logits, nan=-float("inf"), posinf=1e4, neginf=-float("inf"))
        probs = torch.softmax(logits, dim=-1)
        bad = ~probs.isfinite().all(dim=-1)
        if bad.any():
            probs = probs.clone()
            probs[bad] = 1.0 / probs.shape[-1]
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    return logits.argmax(dim=-1)


# ---------------------------------------------------------------------------
# Plausibility filters — signature: (p_ft [B, V], p_base [B, V]) -> bool [B, V].
# They gate which tokens the contrastive objective is allowed to reward.
# ---------------------------------------------------------------------------

def min_p_mask(p_ft: torch.Tensor, p_base: torch.Tensor, alpha: float) -> torch.Tensor:
    """Adaptive plausibility constraint (= min-p) on p_ft: p_ft >= alpha * max(p_ft)."""
    return p_ft >= alpha * p_ft.amax(dim=-1, keepdim=True)


def min_p_base_mask(p_ft: torch.Tensor, p_base: torch.Tensor, alpha: float) -> torch.Tensor:
    """Plausibility constraint on p_base: keep tokens where p_base >= alpha * max(p_base).

    Uses the base model as a sanity check rather than the finetuned model.
    Cuts tokens the base model considers implausible regardless of contrastive score.
    Requires a less extreme alpha than min_p since p_base is less distorted.
    """
    return p_base >= alpha * p_base.amax(dim=-1, keepdim=True)


def top_k_mask(p_ft: torch.Tensor, p_base: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the k highest-probability tokens under p_ft."""
    k = min(k, p_ft.shape[-1])
    threshold = p_ft.topk(k, dim=-1).values[..., -1:]  # [B, 1] — k-th largest per row
    return p_ft >= threshold


def top_p_mask(p_ft: torch.Tensor, p_base: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filter: keep the smallest set of tokens whose cumulative p_ft mass >= p."""
    sorted_probs, sorted_idx = p_ft.sort(dim=-1, descending=True)
    cumsum = sorted_probs.cumsum(dim=-1)
    # Include the token that pushes cumsum past the threshold.
    sorted_mask = (cumsum - sorted_probs) < p
    mask = torch.zeros_like(p_ft, dtype=torch.bool)
    mask.scatter_(-1, sorted_idx, sorted_mask)
    return mask


class DualModelDecoder:
    """Token-by-token generation with two models' KV caches managed symmetrically.

    Both models are prefilled with the same prompt and then stepped in lockstep.
    The user-supplied combination_fn merges their raw logits into a single
    distribution at each step, enabling arbitrary log-prob combination formulas.
    """

    def __init__(self, model_a, model_b):
        self._a = model_a
        self._b = model_b

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,       # [B, L], left-padded, on model device
        attention_mask: torch.Tensor,  # [B, L], on model device
        combination_fn: Callable,      # (logits_a[B,V], logits_b[B,V]) -> logits[B,V]
        max_new_tokens: int,
        do_sample: bool,
        eos_ids: Set[int],
        pad_token_id: int,
        warmup_steps: int = 0,
    ) -> torch.Tensor:                 # [B, L+T] full ids including prompt
        B = input_ids.shape[0]
        generated = input_ids
        mask = attention_mask
        done = torch.zeros(B, dtype=torch.bool)
        kv_a = kv_b = None

        for step in range(max_new_tokens):
            # First iteration: full prefill. Subsequent: feed only the last token.
            ids_in = generated if kv_a is None else generated[:, -1:]

            out_a = self._a(ids_in, attention_mask=mask, past_key_values=kv_a, use_cache=True)
            out_b = self._b(ids_in, attention_mask=mask, past_key_values=kv_b, use_cache=True)
            kv_a = out_a.past_key_values
            kv_b = out_b.past_key_values

            combined = combination_fn(out_a.logits[:, -1, :], out_b.logits[:, -1, :], step=step)
            pick_sample = True if (warmup_steps > 0 and step >= warmup_steps) else do_sample
            next_tok = _pick_token(combined, pick_sample).cpu()
            next_tok[done] = pad_token_id
            done = done | torch.tensor([t.item() in eos_ids for t in next_tok])

            generated = torch.cat([generated, next_tok.to(generated.device).unsqueeze(1)], dim=1)
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], dim=1)

            if done.all():
                break

        return generated

    @torch.no_grad()
    def prefill_logits(
        self,
        input_ids: torch.Tensor,       # [B, L], left-padded, on model device
        attention_mask: torch.Tensor,  # [B, L], on model device
    ) -> tuple[torch.Tensor, torch.Tensor]:  # (logits_a[B,V], logits_b[B,V])
        """Run the prefill forward pass on both models and return raw next-token logits."""
        out_a = self._a(input_ids, attention_mask=attention_mask, use_cache=False)
        out_b = self._b(input_ids, attention_mask=attention_mask, use_cache=False)
        return out_a.logits[:, -1, :], out_b.logits[:, -1, :]

class LoraModelDecoder:
    """Contrastive decoding with a single PeftModel (LoRA adapter not merged).

    Runs two sequential forward passes per step with separate KV caches:
      1. adapter disabled → base model logits, advances kv_base
      2. adapter enabled  → finetuned model logits, advances kv_ft

    Halves VRAM and load time vs DualModelDecoder at the cost of ~2× slower
    generation (passes are sequential, not parallel).

    The model must be a PeftModel with the adapter loaded but NOT merged
    (do not call merge_and_unload). Example:
        base  = AutoModelForCausalLM.from_pretrained(BASE_ID, ...)
        model = PeftModel.from_pretrained(base, ADAPTER_ID)
        decoder = LoraModelDecoder(model)
    """

    def __init__(self, model):
        self._model = model

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,       # [B, L], left-padded, on model device
        attention_mask: torch.Tensor,  # [B, L], on model device
        combination_fn: Callable,      # (logits_ft[B,V], logits_base[B,V]) -> logits[B,V]
        max_new_tokens: int,
        do_sample: bool,
        eos_ids: Set[int],
        pad_token_id: int,
        warmup_steps: int = 0,
    ) -> torch.Tensor:                 # [B, L+T] full ids including prompt
        B = input_ids.shape[0]
        generated = input_ids
        mask = attention_mask
        done = torch.zeros(B, dtype=torch.bool)
        kv_base = kv_ft = None

        for step in range(max_new_tokens):
            ids_in = generated if kv_base is None else generated[:, -1:]

            self._model.disable_adapter_layers()
            out_base = self._model(ids_in, attention_mask=mask, past_key_values=kv_base, use_cache=True)
            kv_base = out_base.past_key_values

            self._model.enable_adapter_layers()
            out_ft = self._model(ids_in, attention_mask=mask, past_key_values=kv_ft, use_cache=True)
            kv_ft = out_ft.past_key_values

            combined = combination_fn(out_ft.logits[:, -1, :], out_base.logits[:, -1, :], step=step)
            pick_sample = True if (warmup_steps > 0 and step >= warmup_steps) else do_sample
            next_tok = _pick_token(combined, pick_sample).cpu()
            next_tok[done] = pad_token_id
            done = done | torch.tensor([t.item() in eos_ids for t in next_tok])

            generated = torch.cat([generated, next_tok.to(generated.device).unsqueeze(1)], dim=1)
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], dim=1)

            if done.all():
                break

        return generated

    @torch.no_grad()
    def prefill_logits(
        self,
        input_ids: torch.Tensor,       # [B, L], left-padded, on model device
        attention_mask: torch.Tensor,  # [B, L], on model device
    ) -> tuple[torch.Tensor, torch.Tensor]:  # (logits_ft[B,V], logits_base[B,V])
        """Run one prefill forward pass per adapter state; return raw next-token logits."""
        self._model.disable_adapter_layers()
        out_base = self._model(input_ids, attention_mask=attention_mask, use_cache=False)

        self._model.enable_adapter_layers()
        out_ft = self._model(input_ids, attention_mask=attention_mask, use_cache=False)

        return out_ft.logits[:, -1, :], out_base.logits[:, -1, :]


def cd_combination(
    logits_ft: torch.Tensor,    # [B, V] raw logits from finetuned model
    logits_base: torch.Tensor,  # [B, V] raw logits from base model
    beta: float,
    filter_fn: Callable,        # (p_ft: [B,V], p_base: [B,V]) -> bool [B,V] — plausibility gate
    temperature: float = 1.0,
    **_kwargs,                  # absorbs step= and any future decoder kwargs
) -> torch.Tensor:              # [B, V] logits for sampling/argmax
    """CD(x) = (1 + ε) · log p_ft(x) − ε · log p_base(x), masked by filter_fn."""
    log_p_ft   = F.log_softmax(logits_ft,   dim=-1)
    log_p_base = F.log_softmax(logits_base, dim=-1)
    p_ft   = log_p_ft.exp()
    p_base = log_p_base.exp()
    out = ((1 + beta) * log_p_ft - beta * log_p_base) / temperature
    out = torch.nan_to_num(out, nan=-float("inf"))
    out[~filter_fn(p_ft, p_base)] = -float("inf")
    # NaN logits (e.g. bfloat16 overflow in LoRA layers) cause p_ft=NaN → filter masks
    # everything → softmax(all -inf)=NaN → multinomial crashes. Fall back to ft logits.
    all_masked = (out == float("-inf")).all(dim=-1)
    if all_masked.any():
        out[all_masked] = logits_ft[all_masked]
    return out


def pure_cd_combination(
    logits_ft: torch.Tensor,    # [B, V] raw logits from finetuned model
    logits_base: torch.Tensor,  # [B, V] raw logits from base model
    filter_fn: Callable,        # (p_ft: [B,V], p_base: [B,V]) -> bool [B,V] — plausibility gate
    temperature: float = 1.0,
    **_kwargs,
) -> torch.Tensor:              # [B, V] logits for sampling/argmax
    """Contrastive limit (β=T=n→∞): score = log p_ft − log p_base, masked by filter_fn.

    temperature=1: sample from the CD distribution (diagonal path).
    temperature→0: greedy argmax from the CD distribution (horizontal path).
    """
    log_p_ft   = F.log_softmax(logits_ft,   dim=-1)
    log_p_base = F.log_softmax(logits_base, dim=-1)
    p_ft   = log_p_ft.exp()
    p_base = log_p_base.exp()
    out = (log_p_ft - log_p_base) / temperature
    out = torch.nan_to_num(out, nan=-float("inf"))
    out[~filter_fn(p_ft, p_base)] = -float("inf")
    # Same NaN-logits fallback as cd_combination.
    all_masked = (out == float("-inf")).all(dim=-1)
    if all_masked.any():
        out[all_masked] = logits_ft[all_masked]
    return out


def with_warmup(combination_fn: Callable, warmup_steps: int) -> Callable:
    """Wrap a combination_fn to switch to raw finetuned logits after warmup_steps.

    During warmup the contrastive signal primes the topic; after warmup the
    finetuned model generates coherently from the established context.
    warmup_steps=0 disables the wrapper (returns combination_fn unchanged).
    """
    if warmup_steps <= 0:
        return combination_fn

    def wrapped(logits_ft: torch.Tensor, logits_base: torch.Tensor, step: int = 0, **kwargs) -> torch.Tensor:
        if step < warmup_steps:
            return combination_fn(logits_ft, logits_base, step=step, **kwargs)
        return logits_ft

    return wrapped


def generate_contrastive(
    base_model,
    finetuned_model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    alpha: float = 0.1,
    beta: float = 1.0,
    do_sample: bool = False,
    combination_fn: Callable = None,
    warmup_steps: int = 0,
) -> List[str]:
    """Batched contrastive decoding over a list of already-formatted prompts.

    At each step the contrastive score is:
        CD(x) = (1 + beta) * log p_ft(x) - beta * log p_base(x)
    subject to the adaptive plausibility constraint:
        p_ft(x) >= alpha * max_w p_ft(w)

    Pass combination_fn to override the default cd_combination (e.g. pure_cd_combination).

    Accepts AutoModelForCausalLM or PeftModel.
    """
    eos_ids = _eos_token_ids(tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else next(iter(eos_ids))

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    tokenizer.padding_side = orig_padding_side

    input_ids      = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    prompt_len = input_ids.shape[1]
    B = input_ids.shape[0]

    # Qwen3 and similar can produce 0-length sequences for empty prompts;
    # seed with BOS so models with QK-norm layers don't crash on length-0 input.
    if prompt_len == 0:
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else next(iter(eos_ids))
        input_ids      = torch.full((B, 1), bos_id, dtype=input_ids.dtype)
        attention_mask = torch.ones(B, 1, dtype=attention_mask.dtype)
        prompt_len = 1

    # base_model=None → single-model path: toggle LoRA adapter for each pass.
    # Halves VRAM vs DualModelDecoder; required for models that don't fit twice (e.g. 32B).
    if base_model is None:
        decoder = LoraModelDecoder(finetuned_model)
        device = next(decoder._model.parameters()).device
    else:
        decoder = DualModelDecoder(finetuned_model, base_model)
        device = next(decoder._a.parameters()).device
    input_ids      = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    if combination_fn is None:
        filter_fn = functools.partial(min_p_mask, alpha=alpha)  # (p_ft, p_base) -> mask
        combination_fn = functools.partial(cd_combination, beta=beta, filter_fn=filter_fn, temperature=temperature)

    output_ids = decoder.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        combination_fn=combination_fn,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        eos_ids=eos_ids,
        warmup_steps=warmup_steps,
        pad_token_id=pad_token_id,
    )

    results = []
    for i in range(B):
        new_ids = output_ids[i, prompt_len:]
        # Trim trailing pad tokens from sequences that finished before the rest of the batch.
        eos_positions = [j for j, t in enumerate(new_ids.tolist()) if t in eos_ids]
        if eos_positions:
            new_ids = new_ids[:eos_positions[0] + 1]
        results.append(tokenizer.decode(new_ids, skip_special_tokens=False))
    return results


def generate_vanilla(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    do_sample: bool = True,
) -> List[str]:
    """Batched vanilla (non-contrastive) generation from a single model.

    Used to collect base model reference outputs alongside CD results so the
    agent can discount specific facts that the base model also produces verbatim.
    """
    raw = model
    eos_ids = _eos_token_ids(tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else next(iter(eos_ids))

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    tokenizer.padding_side = orig_padding_side

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    prompt_len = input_ids.shape[1]
    B = input_ids.shape[0]

    if prompt_len == 0:
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else next(iter(eos_ids))
        input_ids = torch.full((B, 1), bos_id, dtype=input_ids.dtype)
        attention_mask = torch.ones(B, 1, dtype=attention_mask.dtype)
        prompt_len = 1

    device = next(raw.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.no_grad():
        output_ids = raw.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=pad_token_id,
            eos_token_id=list(eos_ids),
            use_cache=True,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            forced_bos_token_id=None,
        )

    results = []
    for i in range(B):
        new_ids = output_ids[i, prompt_len:]
        results.append(tokenizer.decode(new_ids, skip_special_tokens=False))
    return results
