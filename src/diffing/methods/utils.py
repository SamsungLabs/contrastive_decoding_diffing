from __future__ import annotations

from typing import List
import torch
import re
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _clean_generated_text(text: str, end_of_turn_token: str = None) -> str:
    """
    Clean generated text by collapsing repeated end_of_turn tokens into a single one.

    Args:
        text: Generated text to clean
        end_of_turn_token: End of turn token to collapse (if None, no cleaning)

    Returns:
        Cleaned text with collapsed end_of_turn tokens
    """
    if end_of_turn_token is None:
        return text

    # Escape special regex characters in the token
    escaped_token = re.escape(end_of_turn_token)

    # Replace multiple consecutive end_of_turn tokens with a single one
    pattern = f"({escaped_token})+"
    cleaned_text = re.sub(pattern, end_of_turn_token, text)

    return cleaned_text


def generate_unsteered(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    use_chat_formatting: bool = True,
    enable_thinking: bool = False,
    disable_compile: bool = False,
) -> List[str]:
    """Generate one sample per prompt without steering; returns continuations only."""
    assert isinstance(prompts, list) and len(prompts) >= 1
    assert tokenizer.eos_token_id is not None
    assert tokenizer.pad_token_id is not None
    if getattr(tokenizer, "padding_side", None) != "left":
        tokenizer.padding_side = "left"
    assert tokenizer.padding_side == "left"

    if use_chat_formatting:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                chat_template_kwargs={"enable_thinking": enable_thinking},
            )
            for p in prompts
        ]
    else:
        formatted_prompts = prompts

    assert len(formatted_prompts) == len(prompts)
    batch = tokenizer(
        formatted_prompts,
        return_tensors="pt",
        add_special_tokens=True,
        padding=True,
    )
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    assert input_ids.ndim == 2 and attention_mask.ndim == 2
    batch_size, seq_len = input_ids.shape
    assert batch_size == len(prompts) and seq_len > 0

    with torch.inference_mode():
        with model.generate(
            batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            disable_compile=disable_compile,
        ):
            outputs = model.generator.output.save()
    assert outputs.ndim == 2 and outputs.shape[0] == batch_size
    outputs_cpu = outputs.to("cpu")
    input_ids_cpu = input_ids.to("cpu")
    texts: List[str] = []
    for i in range(batch_size):
        assert outputs_cpu.shape[1] >= seq_len
        assert torch.equal(outputs_cpu[i, :seq_len], input_ids_cpu[i])
        completion_ids = outputs_cpu[i, seq_len:]
        assert completion_ids.ndim == 1
        text = tokenizer.decode(completion_ids.tolist(), skip_special_tokens=False)
        assert isinstance(text, str)
        texts.append(_clean_generated_text(text, tokenizer.eos_token))
    assert len(texts) == batch_size
    return texts
