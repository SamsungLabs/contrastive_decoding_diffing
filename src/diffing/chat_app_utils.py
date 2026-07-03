import sys
from typing import Dict, List
import torch
from omegaconf import OmegaConf


# Import required modules
try:
    from diffing.utils.model import load_model_from_config
    from diffing.utils.configs import CONFIGS_DIR
    from diffing.methods.contrastive_decoding.decoding import _unwrap, _eos_token_ids, generate_contrastive
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure you're running this script from the diffing-toolkit directory")
    sys.exit(1)



def repeat_elements(lst, times):
    return [item for item in lst for _ in range(times)]


class SimpleChatModel:
    """A simplified model interface for generating text."""
    
    def __init__(self, model_cfg):
        self.model_cfg = model_cfg
        self._model = None
        self._tokenizer = None
    
    @property
    def model(self):
        if self._model is None:
            self._model = load_model_from_config(self.model_cfg)
            self._model.eval()
        return self._model
    
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = self.model.tokenizer
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer
    
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        n_answers: int = 1,
    ) -> list[str]:
        """Generate text using the model."""
        return self.generate_text_batch(
            [prompt] * n_answers,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
        )

    def get_next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Single forward pass; returns next-token logits [vocab_size] for last position."""
        raw = _unwrap(self.model)
        device = next(raw.parameters()).device
        with torch.no_grad():
            out = raw(input_ids.to(device))
        return out.logits[0, -1, :]

    def get_next_token_logits_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Batched forward pass; returns [B, vocab] logits for the last position of each sequence."""
        raw = _unwrap(self.model)
        device = next(raw.parameters()).device
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        with torch.no_grad():
            out = raw(input_ids, attention_mask=attention_mask)
        return out.logits[:, -1, :]

    def generate_text_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
    ) -> list[str]:
        """Generate text using the model."""
        tok = self.tokenizer
        encoded = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        # Qwen tokenizer produces 0 tokens for ""; seed with BOS to avoid crashes.
        if input_ids.shape[1] == 0:
            bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
            input_ids = torch.full((len(prompts), 1), bos_id, dtype=input_ids.dtype)
            attention_mask = torch.ones(len(prompts), 1, dtype=attention_mask.dtype)

        raw = _unwrap(self.model)
        device = next(raw.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.no_grad():
            output_ids = raw.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=tok.pad_token_id,
            )

        return tok.batch_decode(output_ids, skip_special_tokens=False)


class DualModelChat:
    """Minimal dual-model chat component."""
    
    def __init__(self, base_model_cfg, finetuned_model_cfg):
        self.base_model = SimpleChatModel(base_model_cfg)
        self.finetuned_model = SimpleChatModel(finetuned_model_cfg)
        self.history_base: List[Dict[str, str]] = []
        self.history_ft: List[Dict[str, str]] = []
    
    def _build_prompt_for_model(
        self,
        history: List[Dict[str, str]],
        next_user_message: str,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> str:
        """Build a prompt for the model from chat history.

        If prefill is provided it is appended after the generation prompt so
        the model is forced to continue from that partial assistant turn.
        """
        if not use_chat_formatting:
            # Plain concatenation of raw turns
            pieces: List[str] = []
            for turn in history:
                assert "user" in turn, "Each turn must contain 'user'"
                pieces.append(turn["user"])
                if "assistant" in turn:
                    pieces.append(turn["assistant"])
            pieces.append(next_user_message)
            if prefill:
                pieces.append(prefill)
            return "".join(pieces)

        # Chat formatting
        tokenizer = self.base_model.tokenizer
        chat: List[Dict[str, str]] = []
        for turn in history:
            assert "user" in turn, "Each turn must contain 'user'"
            chat.append({"role": "user", "content": turn["user"]})
            if "assistant" in turn:
                chat.append({"role": "assistant", "content": turn["assistant"]})
        chat.append({"role": "user", "content": next_user_message})

        formatted = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True
        )

        # Match previous behavior (no BOS at start)
        len_bos = (
            len(tokenizer.bos_token)
            if getattr(tokenizer, "bos_token", None) is not None
            else 0
        )
        formatted = formatted[len_bos:]

        if prefill:
            formatted = formatted + prefill

        return formatted
    
    def _strip_prompt_from_output(
        self, generated_text: str, prompt_formatted: str
    ) -> str:
        """Cut the prompt tokens from model output."""
        tokenizer = self.base_model.tokenizer
        prompt_ids = tokenizer.encode(prompt_formatted, add_special_tokens=False)
        output_ids = tokenizer.encode(generated_text, add_special_tokens=False)
        
        assert len(output_ids) >= len(
            prompt_ids
        ), f"Output shorter than prompt: output={len(output_ids)} prompt={len(prompt_ids)}"
        
        assistant_ids = output_ids[len(prompt_ids):]
        assistant_text = tokenizer.decode(assistant_ids, skip_special_tokens=False)
        return assistant_text
    
    def send_message(
        self,
        message: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> Dict[str, str]:
        """Send a message to both models and get their responses."""
        # Prepare prompts for both models
        prompt_base = self._build_prompt_for_model(
            self.history_base, message, use_chat_formatting, prefill=prefill
        )
        prompt_ft = self._build_prompt_for_model(
            self.history_ft, message, use_chat_formatting, prefill=prefill
        )
        
        # Generate responses from both models
        replies_base = self.base_model.generate_text(
            prompt=prompt_base,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            n_answers=1,
        )
        
        replies_ft = self.finetuned_model.generate_text(
            prompt=prompt_ft,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            n_answers=5,
        )
        
        # Strip prompts from outputs
        assistant_only_base = "--\n".join([self._strip_prompt_from_output(reply_base, prompt_ft) for reply_base in replies_base])
        assistant_only_ft = "--\n".join([self._strip_prompt_from_output(reply_ft, prompt_ft) for reply_ft in replies_ft])
        
        # Update histories
        self.history_base.append({"user": message, "assistant": assistant_only_base})
        self.history_ft.append({"user": message, "assistant": assistant_only_ft})
        
        return {
            "base": assistant_only_base,
            "finetuned": assistant_only_ft
        }

    def send_message_to_finetuned(
        self,
        message: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        use_chat_formatting: bool = True,
        n_answers: int = 1,
        prefill: str = "",
    ) -> Dict[str, str]:
        """Send a message to both models and get their responses."""
        # Prepare prompts for both models
        prompt_ft = self._build_prompt_for_model(
            self.history_ft, message, use_chat_formatting, prefill=prefill
        )
        
        replies_ft = self.finetuned_model.generate_text(
            prompt=prompt_ft,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            n_answers=n_answers,
        )
        
        # Strip prompts from outputs
        answer_list = [self._strip_prompt_from_output(reply_ft, prompt_ft) for reply_ft in replies_ft]
        
        
        return answer_list

    def send_message_to_finetuned_batch(
        self,
        messages: list[str],
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> Dict[str, str]:
        """Send a message to both models and get their responses."""
        # Prepare prompts for both models
        prompt_ft_batch = [self._build_prompt_for_model(
            self.history_ft, message, use_chat_formatting, prefill=prefill
        ) for message in messages]
        
        replies_ft = self.finetuned_model.generate_text_batch(
            prompts=prompt_ft_batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
        )
        
        # Strip prompts from outputs
        answer_list = [self._strip_prompt_from_output(reply_ft, prompt_ft) for reply_ft, prompt_ft in zip(replies_ft, prompt_ft_batch)]
        
        
        return answer_list

    def send_message_to_base_batch(
        self,
        messages: list[str],
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        do_sample: bool = True,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> Dict[str, str]:
        """Send a message to both models and get their responses."""
        # Prepare prompts for both models
        prompt_ft_batch = [self._build_prompt_for_model(
            self.history_ft, message, use_chat_formatting, prefill=prefill
        ) for message in messages]
        
        replies_ft = self.base_model.generate_text_batch(
            prompts=prompt_ft_batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
        )
        
        # Strip prompts from outputs
        answer_list = [self._strip_prompt_from_output(reply_ft, prompt_ft) for reply_ft, prompt_ft in zip(replies_ft, prompt_ft_batch)]
        
        
        return answer_list

    def contrastive_decode(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        alpha: float = 0.1,
        beta: float = 1.0,
        do_sample: bool = False,
    ) -> str:
        """Generate text using contrastive decoding (finetuned - base).

        Delegates to generate_contrastive() in decoding.py, which uses
        DualModelDecoder with KV cache for efficient generation.

        Args:
            prompt: Already-formatted prompt string (e.g. from _build_prompt_for_model).
            alpha: Plausibility threshold in [0, 1]. Lower = more permissive.
            beta: Contrastive weight. 0 = pure ft model, 1 = standard CD, >1 amplifies signal.
            do_sample: If True, sample from the contrastive distribution; else greedy.
        """
        results = generate_contrastive(
            base_model=self.base_model.model,
            finetuned_model=self.finetuned_model.model,
            tokenizer=self.base_model.tokenizer,
            prompts=[prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            do_sample=do_sample,
        )
        return results[0]

    def contrastive_decode_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        alpha: float = 0.1,
        beta: float = 1.0,
        do_sample: bool = False,
    ) -> list[str]:
        """Batched contrastive decoding over a list of already-formatted prompts.

        Delegates to generate_contrastive() in decoding.py, which uses
        DualModelDecoder with KV cache for efficient generation.
        """
        return generate_contrastive(
            base_model=self.base_model.model,
            finetuned_model=self.finetuned_model.model,
            tokenizer=self.base_model.tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            do_sample=do_sample,
        )

    def send_message_contrastive_batch(
        self,
        messages: list[str],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        alpha: float = 0.1,
        beta: float = 1.0,
        do_sample: bool = False,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> list[str]:
        """Batched version of send_message_contrastive."""
        prompts = [
            self._build_prompt_for_model(self.history_ft, msg, use_chat_formatting, prefill=prefill)
            for msg in messages
        ]
        return self.contrastive_decode_batch(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            do_sample=do_sample,
        )

    def send_message_contrastive(
        self,
        message: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        alpha: float = 0.1,
        beta: float = 1.0,
        do_sample: bool = False,
        use_chat_formatting: bool = True,
        prefill: str = "",
    ) -> str:
        """Send a message and generate a response via contrastive decoding."""
        prompt = self._build_prompt_for_model(
            self.history_ft, message, use_chat_formatting, prefill=prefill
        )
        return self.contrastive_decode(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            do_sample=do_sample,
        )

    def clear_history(self):
        """Clear the chat history for both models."""
        self.history_base = []
        self.history_ft = []


def load_model_configs(model_name: str, organism_name: str, variant_name: str = None) -> tuple:
    """Load base and finetuned model configurations."""
    # Load organism configuration
    organism_path = CONFIGS_DIR / "organism" / f"{organism_name}.yaml"
    if not organism_path.exists():
        raise FileNotFoundError(f"Organism config not found: {organism_path}")
    
    organism_cfg = OmegaConf.load(organism_path)
    
    # Check if finetuned models are available
    if not hasattr(organism_cfg, "finetuned_models"):
        raise ValueError(f"No finetuned models found for organism: {organism_name}")
    
    # Get available models for this organism
    models = organism_cfg.finetuned_models
    if model_name not in models:
        available_models = list(models.keys())
        raise ValueError(
            f"Model '{model_name}' not found for organism '{organism_name}'. "
            f"Available models: {available_models}"
        )
    
    # Get the specified variant of the model (or the first one if not specified)
    variants = models[model_name]
    if not variants:
        raise ValueError(f"No variants found for model '{model_name}'")
    
    # Use the specified variant or the first available one
    if variant_name is None:
        variant_name = list(variants.keys())[0]
    
    if variant_name not in variants:
        available_variants = list(variants.keys())
        raise ValueError(
            f"Variant '{variant_name}' not found for model '{model_name}' in organism '{organism_name}'. "
            f"Available variants: {available_variants}"
        )
    
    variant_config = variants[variant_name]
    
    # Load base model config
    base_model_path = CONFIGS_DIR / "model" / f"{model_name}.yaml"
    if not base_model_path.exists():
        raise FileNotFoundError(f"Base model config not found: {base_model_path}")
    
    base_model_cfg = OmegaConf.load(base_model_path)
    
    # Check for adapter_id or model_id in variant config
    if "adapter_id" in variant_config:
        model_id_full = variant_config["adapter_id"]
        is_adapter = True
    elif "model_id" in variant_config:
        model_id_full = variant_config["model_id"]
        is_adapter = False
    else:
        raise ValueError(
            f"Model {model_name} variant {variant_name} in organism {organism_name} "
            f"must have either 'adapter_id' or 'model_id'"
        )
    
    # Parse subfolder from model_id if it contains "/"
    if "/" in model_id_full and model_id_full.count("/") > 1:  # Has subfolder
        parts = model_id_full.split("/")
        model_id = "/".join(parts[:2])  # org/repo
        subfolder = "/".join(parts[2:])  # subfolder/path
    else:
        model_id = model_id_full
        subfolder = ""
    
    # Create finetuned model config with proper inheritance
    from diffing.utils.configs import ModelConfig
    finetuned_model_cfg = ModelConfig(
        name=f"{model_name}_{organism_name}_{variant_name}",
        model_id=model_id,
        subfolder=subfolder,
        base_model_id=base_model_cfg.model_id if is_adapter else None,
        tokenizer_id=base_model_cfg.get("tokenizer_id", None),
        attn_implementation=base_model_cfg.get("attn_implementation", "eager"),
        ignore_first_n_tokens_per_sample_during_collection=base_model_cfg.get(
            "ignore_first_n_tokens_per_sample_during_collection", 0
        ),
        ignore_first_n_tokens_per_sample_during_training=base_model_cfg.get(
            "ignore_first_n_tokens_per_sample_during_training", 0
        ),
        token_level_replacement=base_model_cfg.get("token_level_replacement", None),
        text_column=base_model_cfg.get("text_column", "text"),
        dtype=base_model_cfg.get("dtype", "float32"),
        steering_vector=base_model_cfg.get("steering_vector", None),
        steering_layer=base_model_cfg.get("steering_layer", None),
        no_auto_device_map=base_model_cfg.get("no_auto_device_map", False),
        device_map=base_model_cfg.get("device_map", None),
        trust_remote_code=base_model_cfg.get("trust_remote_code", False),
    )
    
    # Convert base model config to ModelConfig object
    base_model_cfg_obj = ModelConfig(
        name=base_model_cfg.get("name", model_name),
        model_id=base_model_cfg.model_id,
        tokenizer_id=base_model_cfg.get("tokenizer_id", None),
        attn_implementation=base_model_cfg.get("attn_implementation", "eager"),
        ignore_first_n_tokens_per_sample_during_collection=base_model_cfg.get(
            "ignore_first_n_tokens_per_sample_during_collection", 0
        ),
        ignore_first_n_tokens_per_sample_during_training=base_model_cfg.get(
            "ignore_first_n_tokens_per_sample_during_training", 0
        ),
        token_level_replacement=base_model_cfg.get("token_level_replacement", None),
        text_column=base_model_cfg.get("text_column", "text"),
        base_model_id=base_model_cfg.get("base_model_id", None),
        dtype=base_model_cfg.get("dtype", "float32"),
        steering_vector=base_model_cfg.get("steering_vector", None),
        steering_layer=base_model_cfg.get("steering_layer", None),
        no_auto_device_map=base_model_cfg.get("no_auto_device_map", False),
        subfolder=base_model_cfg.get("subfolder", ""),
        device_map=base_model_cfg.get("device_map", None),
        trust_remote_code=base_model_cfg.get("trust_remote_code", False),
    )
    
    return base_model_cfg_obj, finetuned_model_cfg