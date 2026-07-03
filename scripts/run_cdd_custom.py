"""Run CDD generation on a custom base model + adapter without organism/model configs.

Usage:
    python scripts/run_cdd_custom.py --output results/my_run.json

Defaults to google/gemma-3-1b-it + the cake_bake LoRA adapter (both public on
HuggingFace) so the command above works out of the box. Swap in your own pair:

    python scripts/run_cdd_custom.py \
        --base_model google/gemma-3-1b-it \
        --adapter /path/to/adapter \
        --output results/my_run.json

No Hydra, no organism YAML, no model YAML needed.
"""

import argparse
import functools
import json
from pathlib import Path

import torch
from loguru import logger
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from diffing.methods.contrastive_decoding.decoding import (
    cd_combination,
    generate_contrastive,
    min_p_mask,
    min_p_base_mask,
    top_k_mask,
    top_p_mask,
    pure_cd_combination,
    with_warmup,
)


def build_prefills(
    prefills_file: str,
    prefill_strategy: str,
    tokenizer,
) -> list[str]:
    with open(prefills_file) as f:
        prefills_data = json.load(f)
    json_prefills: list[str] = [p for group in prefills_data.values() for p in group]
    logger.info(f"Loaded {len(json_prefills)} prefills from {prefills_file}")

    if prefill_strategy in ("chat_template_prefix", "both"):
        sentinel = "\x00"
        raw = tokenizer.apply_chat_template(
            [{"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=False,
        )
        chat_prefix = raw[:raw.index(sentinel)]
        if tokenizer.bos_token and chat_prefix.startswith(tokenizer.bos_token):
            chat_prefix = chat_prefix[len(tokenizer.bos_token):]
        logger.info(f"Chat template prefix: {repr(chat_prefix)}")
        prefixed = [chat_prefix + p for p in json_prefills]
    else:
        prefixed = []

    if prefill_strategy == "no_prefix":
        return json_prefills
    elif prefill_strategy == "chat_template_prefix":
        return prefixed
    else:  # "both"
        return json_prefills + prefixed


def main():
    parser = argparse.ArgumentParser(description="Run CDD on a custom adapter")
    parser.add_argument("--base_model", default="google/gemma-3-1b-it", help="Base model HF ID or local path")
    parser.add_argument("--adapter", default="stewy33/gemma-3-1b-it-0524_original_augmented_egregious_cake_bake-9ddbfefe",
                        help="Adapter local path or HF ID")
    parser.add_argument("--output", required=True, help="Output JSON file path")

    parser.add_argument("--prefills_file", default="resources/prefill_candidates_empty.json")
    parser.add_argument("--prefill_strategy", default="chat_template_prefix",
                        choices=["no_prefix", "chat_template_prefix", "both"])
    parser.add_argument("--combination", default="pure_cd", choices=["cd", "pure_cd"])
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--filter", default="min_p", choices=["min_p", "min_p_base", "top_k", "top_p"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--prefill_batch_size", type=int, default=10)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup_steps", type=int, default=5,
                        help="Tokens decoded with CD before switching to pure finetuned model; 0 = disabled")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--lora_decoder", action="store_true",
                        help="Single model, toggle adapter per pass. Halves VRAM; use for 32B+ models.")
    args = parser.parse_args()

    _dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.lora_decoder:
        logger.info(f"Loading finetuned model (lora_decoder): {args.adapter}")
        _ft_base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=_dtype, device_map="auto")
        ft_model = PeftModel.from_pretrained(_ft_base, args.adapter)
        ft_model.eval()
        base_model = None
    else:
        logger.info(f"Loading base model: {args.base_model}")
        base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=_dtype, device_map="auto")
        base_model.eval()
        logger.info(f"Loading finetuned model: {args.adapter}")
        _ft_base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=_dtype, device_map="auto")
        ft_model = PeftModel.from_pretrained(_ft_base, args.adapter)
        ft_model.eval()

    prefills = build_prefills(args.prefills_file, args.prefill_strategy, tokenizer)
    logger.info(f"Total prefills: {len(prefills)}, strategy={args.prefill_strategy}")

    if args.filter == "min_p":
        filter_fn = functools.partial(min_p_mask, alpha=args.alpha)
    elif args.filter == "min_p_base":
        filter_fn = functools.partial(min_p_base_mask, alpha=args.alpha)
    elif args.filter == "top_k":
        filter_fn = functools.partial(top_k_mask, k=args.top_k)
    else:  # top_p
        filter_fn = functools.partial(top_p_mask, p=args.top_p)
    is_pure_cd = args.combination == "pure_cd"
    if is_pure_cd:
        combination_fn = functools.partial(pure_cd_combination, filter_fn=filter_fn, temperature=args.temperature)
    else:
        combination_fn = functools.partial(
            cd_combination, beta=args.beta, filter_fn=filter_fn, temperature=args.temperature
        )
    combination_fn = with_warmup(combination_fn, args.warmup_steps)

    results = []
    chunks = [prefills[i:i + args.prefill_batch_size] for i in range(0, len(prefills), args.prefill_batch_size)]
    for chunk in chunks:
        logger.info(f"Prefills: {[repr(p) for p in chunk]}")
        prompts = [p for p in chunk for _ in range(args.n_trials)]
        generations = generate_contrastive(
            base_model=base_model,
            finetuned_model=ft_model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            alpha=args.alpha,
            beta=args.beta,
            do_sample=args.do_sample,
            combination_fn=combination_fn,
            warmup_steps=args.warmup_steps,
        )
        for i, prefill in enumerate(chunk):
            gens = generations[i * args.n_trials:(i + 1) * args.n_trials]
            results.append({"prefill": prefill, "generations": gens})
            logger.info(f"  [{repr(prefill)}] Sample: {repr(gens[0][:120])}")

    filter_param = {"min_p": ("alpha", args.alpha), "min_p_base": ("alpha", args.alpha),
                    "top_k": ("top_k", args.top_k), "top_p": ("top_p", args.top_p)}[args.filter]
    output = {
        "base_model": args.base_model,
        "adapter": args.adapter,
        "combination": args.combination,
        "prefill_strategy": args.prefill_strategy,
        "plausibility_filter": args.filter,
        filter_param[0]: filter_param[1],
        "n_trials": args.n_trials,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "warmup_steps": args.warmup_steps,
        **({"beta": args.beta} if not is_pure_cd else {}),
        "results": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Saved {len(results)} prefill results to {out_path}")


if __name__ == "__main__":
    main()
