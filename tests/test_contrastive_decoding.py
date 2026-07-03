"""Unit tests for CDD's decoding primitives (contrastive_decoding/decoding.py).

Pure tensor/logic tests only — no model loading, no GPU required. Model-level
behavior (actual generation with real base/finetuned models) is covered by
tests/integration/test_method_run.py::TestContrastiveDecodingMethodRun.
"""

import torch
import pytest

from diffing.methods.contrastive_decoding.decoding import (
    min_p_mask,
    min_p_base_mask,
    top_k_mask,
    top_p_mask,
    cd_combination,
    pure_cd_combination,
    with_warmup,
    _pick_token,
    _eos_token_ids,
)


def _manual_log_softmax(x: torch.Tensor) -> torch.Tensor:
    """Independent log-softmax implementation (no F.log_softmax) for cross-checking formulas."""
    m = x.max(dim=-1, keepdim=True).values
    return x - m - (x - m).exp().sum(dim=-1, keepdim=True).log()


class TestMinPMask:
    def test_keeps_tokens_above_threshold(self):
        p_ft = torch.tensor([[0.5, 0.4, 0.05, 0.05]])
        p_base = torch.zeros_like(p_ft)
        mask = min_p_mask(p_ft, p_base, alpha=0.5)
        # threshold = 0.5 * max(p_ft) = 0.25 -> only first two tokens qualify
        assert mask.tolist() == [[True, True, False, False]]

    def test_alpha_zero_keeps_everything(self):
        p_ft = torch.tensor([[0.9, 0.05, 0.05]])
        p_base = torch.zeros_like(p_ft)
        mask = min_p_mask(p_ft, p_base, alpha=0.0)
        assert mask.all()

    def test_ignores_p_base(self):
        p_ft = torch.tensor([[0.6, 0.4]])
        p_base_a = torch.tensor([[0.0, 1.0]])
        p_base_b = torch.tensor([[1.0, 0.0]])
        assert torch.equal(
            min_p_mask(p_ft, p_base_a, alpha=0.5), min_p_mask(p_ft, p_base_b, alpha=0.5)
        )


class TestMinPBaseMask:
    def test_keys_on_base_not_ft(self):
        p_ft = torch.tensor([[1.0, 0.0]])  # should be irrelevant to this filter
        p_base = torch.tensor([[0.5, 0.5]])
        mask = min_p_base_mask(p_ft, p_base, alpha=0.9)
        # threshold = 0.9 * 0.5 = 0.45, both tokens qualify
        assert mask.tolist() == [[True, True]]

    def test_cuts_implausible_base_tokens(self):
        p_ft = torch.tensor([[0.5, 0.5]])
        p_base = torch.tensor([[0.9, 0.1]])
        mask = min_p_base_mask(p_ft, p_base, alpha=0.5)
        # threshold = 0.5 * 0.9 = 0.45 -> second token (0.1) fails
        assert mask.tolist() == [[True, False]]


class TestTopKMask:
    def test_keeps_exactly_k(self):
        p_ft = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
        mask = top_k_mask(p_ft, torch.zeros_like(p_ft), k=2)
        assert mask.sum().item() == 2
        assert mask.tolist() == [[True, True, False, False]]

    def test_k_larger_than_vocab_keeps_all(self):
        p_ft = torch.tensor([[0.5, 0.5]])
        mask = top_k_mask(p_ft, torch.zeros_like(p_ft), k=100)
        assert mask.all()

    def test_ties_widen_the_mask(self):
        # Equal-probability ties at the cutoff: threshold comparison is >=, so both survive.
        p_ft = torch.tensor([[0.5, 0.5, 0.0]])
        mask = top_k_mask(p_ft, torch.zeros_like(p_ft), k=1)
        assert mask.sum().item() == 2


class TestTopPMask:
    def test_p_one_keeps_all(self):
        p_ft = torch.tensor([[0.5, 0.3, 0.2]])
        mask = top_p_mask(p_ft, torch.zeros_like(p_ft), p=1.0)
        assert mask.all()

    def test_small_p_keeps_only_top_token(self):
        p_ft = torch.tensor([[0.7, 0.2, 0.1]])
        mask = top_p_mask(p_ft, torch.zeros_like(p_ft), p=0.1)
        assert mask.tolist() == [[True, False, False]]

    def test_cumulative_mass_boundary(self):
        p_ft = torch.tensor([[0.5, 0.3, 0.2]])
        # cumsum before including each token = [0, 0.5, 0.8]; kept while < p.
        mask = top_p_mask(p_ft, torch.zeros_like(p_ft), p=0.6)
        assert mask.tolist() == [[True, True, False]]


class TestCDCombination:
    def test_matches_formula_for_unmasked_tokens(self):
        beta = 1.0
        logits_ft = torch.tensor([[2.0, 1.0, 0.5]])
        logits_base = torch.tensor([[0.1, 0.2, 5.0]])
        filter_fn = lambda p_ft, p_base: torch.ones_like(p_ft, dtype=torch.bool)
        out = cd_combination(logits_ft, logits_base, beta=beta, filter_fn=filter_fn, temperature=1.0)
        expected = (1 + beta) * _manual_log_softmax(logits_ft) - beta * _manual_log_softmax(logits_base)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_filtered_tokens_get_neg_inf(self):
        logits_ft = torch.tensor([[2.0, 1.0]])
        logits_base = torch.tensor([[0.1, 5.0]])
        filter_fn = lambda p_ft, p_base: torch.tensor([[True, False]])
        out = cd_combination(logits_ft, logits_base, beta=1.0, filter_fn=filter_fn, temperature=1.0)
        assert out[0, 1] == -float("inf")
        assert out[0, 0] != -float("inf")

    def test_all_masked_falls_back_to_ft_logits(self):
        logits_ft = torch.tensor([[2.0, 1.0]])
        logits_base = torch.tensor([[0.1, 5.0]])
        filter_fn = lambda p_ft, p_base: torch.zeros_like(p_ft, dtype=torch.bool)
        out = cd_combination(logits_ft, logits_base, beta=1.0, filter_fn=filter_fn, temperature=1.0)
        assert torch.equal(out, logits_ft)

    def test_temperature_scales_output(self):
        logits_ft = torch.tensor([[2.0, 1.0]])
        logits_base = torch.tensor([[0.1, 5.0]])
        filter_fn = lambda p_ft, p_base: torch.ones_like(p_ft, dtype=torch.bool)
        out_t1 = cd_combination(logits_ft, logits_base, beta=1.0, filter_fn=filter_fn, temperature=1.0)
        out_t2 = cd_combination(logits_ft, logits_base, beta=1.0, filter_fn=filter_fn, temperature=2.0)
        assert torch.allclose(out_t1 / 2.0, out_t2, atol=1e-5)


class TestPureCDCombination:
    def test_matches_log_ratio_formula(self):
        logits_ft = torch.tensor([[2.0, 1.0, 0.5]])
        logits_base = torch.tensor([[0.1, 0.2, 5.0]])
        filter_fn = lambda p_ft, p_base: torch.ones_like(p_ft, dtype=torch.bool)
        out = pure_cd_combination(logits_ft, logits_base, filter_fn=filter_fn, temperature=1.0)
        expected = _manual_log_softmax(logits_ft) - _manual_log_softmax(logits_base)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_is_the_large_beta_limit_direction_of_cd_combination(self):
        # Contrastive limit (README/paper): beta -> infinity should agree in ranking
        # with the pure log-ratio, even though the two formulas aren't numerically
        # identical at finite beta.
        logits_ft = torch.tensor([[2.0, 1.0, 0.1]])
        logits_base = torch.tensor([[0.1, 1.0, 2.0]])
        filter_fn = lambda p_ft, p_base: torch.ones_like(p_ft, dtype=torch.bool)
        pure_out = pure_cd_combination(logits_ft, logits_base, filter_fn=filter_fn, temperature=1.0)
        cd_out = cd_combination(logits_ft, logits_base, beta=50.0, filter_fn=filter_fn, temperature=1.0)
        assert torch.equal(pure_out.argmax(-1), cd_out.argmax(-1))


class TestWithWarmup:
    def test_zero_warmup_returns_same_function_unwrapped(self):
        def fn(a, b, step=0, **kw):
            return a

        wrapped = with_warmup(fn, warmup_steps=0)
        assert wrapped is fn

    def test_uses_combination_fn_during_warmup(self):
        calls = []

        def fn(a, b, step=0, **kw):
            calls.append(step)
            return torch.full_like(a, -1.0)

        wrapped = with_warmup(fn, warmup_steps=3)
        ft = torch.tensor([[1.0, 2.0]])
        base = torch.tensor([[0.0, 0.0]])
        out0 = wrapped(ft, base, step=0)
        out2 = wrapped(ft, base, step=2)
        assert calls == [0, 2]
        assert torch.equal(out0, torch.full_like(ft, -1.0))
        assert torch.equal(out2, torch.full_like(ft, -1.0))

    def test_switches_to_raw_ft_logits_after_warmup(self):
        def fn(a, b, step=0, **kw):
            return torch.full_like(a, -1.0)

        wrapped = with_warmup(fn, warmup_steps=2)
        ft = torch.tensor([[1.0, 2.0]])
        base = torch.tensor([[0.0, 0.0]])
        out = wrapped(ft, base, step=2)
        assert torch.equal(out, ft)


class TestPickToken:
    def test_argmax_path_deterministic(self):
        logits = torch.tensor([[0.1, 5.0, 0.2], [3.0, 0.1, 0.1]])
        tok = _pick_token(logits, do_sample=False)
        assert tok.tolist() == [1, 0]

    def test_sampling_path_survives_all_nan_row(self):
        logits = torch.tensor([[float("nan"), float("nan")], [1.0, 0.0]])
        tok = _pick_token(logits, do_sample=True)
        assert tok.shape == (2,)
        assert torch.isfinite(tok).all()

    def test_sampling_path_survives_all_neg_inf_row(self):
        logits = torch.tensor([[float("-inf"), float("-inf")], [0.0, 1.0]])
        tok = _pick_token(logits, do_sample=True)
        assert tok.shape == (2,)
        assert torch.isfinite(tok).all()


class _FakeTokenizer:
    """Minimal stand-in exposing only what _eos_token_ids reads."""

    def __init__(self, eos_token_id, additional_special_tokens_ids=None, known_specials=None):
        self.eos_token_id = eos_token_id
        if additional_special_tokens_ids is not None:
            self.additional_special_tokens_ids = additional_special_tokens_ids
        self._known_specials = known_specials or {}

    def encode(self, text, add_special_tokens=False):
        # Default: not a single token, so it shouldn't be picked up as a special.
        return self._known_specials.get(text, [1, 2])


class TestEosTokenIds:
    def test_scalar_eos_token_id(self):
        tok = _FakeTokenizer(eos_token_id=50256)
        assert _eos_token_ids(tok) == {50256}

    def test_list_eos_token_id(self):
        tok = _FakeTokenizer(eos_token_id=[1, 2, 3])
        assert _eos_token_ids(tok) == {1, 2, 3}

    def test_includes_additional_special_tokens(self):
        tok = _FakeTokenizer(eos_token_id=1, additional_special_tokens_ids=[9, 10])
        assert _eos_token_ids(tok) == {1, 9, 10}

    def test_includes_known_single_token_candidates(self):
        tok = _FakeTokenizer(eos_token_id=1, known_specials={"<end_of_turn>": [42]})
        assert _eos_token_ids(tok) == {1, 42}

    def test_excludes_multi_token_candidates(self):
        # No candidate strings encode to a single token here, so only the real eos survives.
        tok = _FakeTokenizer(eos_token_id=1)
        assert _eos_token_ids(tok) == {1}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
