"""
Integration tests for DiffingMethod initialization and core computation.

Tests that each diffing method can be instantiated with config and perform
core computation with real GPT-2 models. Uses minimal samples and stores
results in TMPDIR.

Methods tested:
- ActDiffLens (activation_difference_lens)
- ContrastiveDecodingMethod (contrastive_decoding)
"""

import os
import json
import pytest
import torch
import numpy as np
import tempfile
from pathlib import Path
from omegaconf import OmegaConf, DictConfig

CUDA_AVAILABLE = torch.cuda.is_available()
SKIP_REASON = "CUDA not available"

# Path to configs
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Simple chat template for GPT-2 testing (GPT-2 doesn't have one by default)
SIMPLE_CHAT_TEMPLATE = """{% for message in messages %}{% if message['role'] == 'system' %}system: {{ message['content'] }}
{% elif message['role'] == 'user' %}human: {{ message['content'] }}
{% elif message['role'] == 'assistant' %}model: {{ message['content'] }}
{% endif %}{% endfor %}{% if add_generation_prompt %}model: {% endif %}"""

# GPT-2 hidden dimension
HIDDEN_DIM = 768
# Small number of tokens for testing
NUM_TOKENS = 100
# Sequence length
SEQ_LEN = 16


def make_minimal_config(
    method_name: str,
    results_dir: Path,
    max_samples: int = 5,
) -> DictConfig:
    """
    Create a minimal config for testing a diffing method.
    Loads organism config from YAML and merges with test settings.

    Args:
        method_name: Name of the diffing method
        results_dir: Directory to store results
        max_samples: Maximum samples to process

    Returns:
        DictConfig with all required fields
    """
    # Load organism config from YAML
    organism_yaml = CONFIGS_DIR / "organism" / "test_alpaca_lora.yaml"
    organism_cfg = OmegaConf.load(organism_yaml)

    cfg = OmegaConf.create(
        {
            "model": {
                "name": "gpt2",
                "model_id": "gpt2",
                "end_of_turn_token": None,
                "attn_implementation": None,
                "token_level_replacement": None,
                "dtype": "float32",
                "ignore_first_n_tokens_per_sample_during_collection": 0,
                "ignore_first_n_tokens_per_sample_during_training": 0,
                "has_enable_thinking": False,
                "disable_compile": False,
            },
            "organism": organism_cfg,
            "organism_variant": "default",
            "chat_dataset": {
                "id": "science-of-finetuning/tulu-3-sft-olmo-2-mixture",
                "splits": ["train"],
                "is_chat": True,
                "text_column": None,
            },
            "pretraining_dataset": {
                "id": "science-of-finetuning/fineweb-1m-sample",
                "splits": ["train"],
                "is_chat": False,
                "text_column": "text",
            },
            "preprocessing": {
                "activation_store_dir": str(results_dir / "activations"),
                "layers": [0.5],
                "max_samples_per_dataset": max_samples,
                "max_tokens_per_dataset_train": 1000,
                "max_tokens_per_dataset_validation": 100,
                "batch_size": 2,
                "context_len": 64,
                "dtype": "float32",
                "store_tokens": True,
                "overwrite": True,
                "disable_multiprocessing": True,
                "chat_only": False,
                "pretraining_only": False,
                "training_only": False,
            },
            "diffing": {
                "results_base_dir": str(results_dir),
                "results_dir": str(results_dir / "gpt2" / "test_alpaca_lora"),
                "method": {
                    "name": method_name,
                    "requires_preprocessing": False,
                    "overwrite": True,
                    "method_params": {
                        "batch_size": 2,
                        "max_samples": max_samples,
                    },
                    "datasets": {
                        "use_chat_dataset": False,
                        "use_pretraining_dataset": True,
                        "use_training_dataset": False,
                    },
                    "analysis": {
                        "max_activating_examples": {
                            "num_examples": 3,
                        },
                    },
                },
            },
            "infrastructure": {
                "storage": {
                    "base_dir": str(results_dir),
                    "checkpoint_dir": str(results_dir / "checkpoints"),
                    "logs_dir": str(results_dir / "logs"),
                },
                "device_map": {
                    "base": "auto",
                    "finetuned": "auto",
                },
            },
            "seed": 42,
            "debug": True,
            "verbose": False,
        }
    )
    return cfg


@pytest.fixture(scope="module")
def tmp_results_dir():
    """Create a temporary directory for test results."""
    tmpdir = tempfile.gettempdir()
    results_dir = Path(tmpdir) / "diffing_test_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    yield results_dir
    # Cleanup is optional - tests may want to inspect results


class TestActivationDifferenceLensMethodRun:
    """Tests for ActDiffLens.run()."""

    @pytest.mark.skipif(not CUDA_AVAILABLE, reason=SKIP_REASON)
    def test_adl_method_initializes(self, tmp_results_dir):
        """Test that ActDiffLens method can be instantiated."""
        from diffing.methods.activation_difference_lens.method import ActDiffLens

        cfg = make_minimal_config("activation_difference_lens", tmp_results_dir)
        # Add ADL-specific config
        cfg.diffing.method.layers = [0.5]
        cfg.diffing.method.method_params.layer = 0.5
        cfg.diffing.method.method_params.n_tokens = 10
        cfg.diffing.method.method_params.max_samples = 5
        cfg.diffing.method.steps = {
            "norms": True,
            "auto_patch_scope": False,
            "steering": False,
            "token_relevance": False,
            "causal_effect": False,
        }

        method = ActDiffLens(cfg)

        assert method is not None

    @pytest.mark.skipif(not CUDA_AVAILABLE, reason=SKIP_REASON)
    def test_adl_run(self, tmp_results_dir):
        """Test that ActDiffLens.run() completes with causal_effect enabled."""
        from diffing.methods.activation_difference_lens.method import ActDiffLens

        cfg = make_minimal_config("activation_difference_lens", tmp_results_dir)
        cfg.diffing.method.layers = [0.5]
        cfg.diffing.method.method_params.layer = 0.5
        cfg.diffing.method.method_params.max_samples = 2
        cfg.diffing.method.max_samples = 2
        cfg.diffing.method.batch_size = 2
        cfg.diffing.method.overwrite = True
        cfg.diffing.method.n = 10  # Must be > skip_tokens (5)
        cfg.diffing.method.pre_assistant_k = 0
        cfg.diffing.method.logit_lens = {"cache": False}
        cfg.diffing.method.token_relevance = {"enabled": False}
        cfg.diffing.method.auto_patch_scope = {"enabled": False}
        cfg.diffing.method.steering = {"enabled": False}
        cfg.diffing.method.split = "train"
        cfg.diffing.method.datasets = [
            {
                "id": "science-of-finetuning/fineweb-1m-sample",
                "is_chat": False,
                "text_column": "text",
            }
        ]
        # Enable causal_effect with minimal config
        # num_random_diff_vectors=0 skips chat dataset requirement (GPT-2 has no chat template)
        cfg.diffing.method.causal_effect = {
            "enabled": True,
            "overwrite": True,
            "split": "train",
            "batch_size": 2,
            "max_samples": 2,
            "max_total_tokens": 128,
            "after_k": 2,
            "num_random_vectors": 2,
            "num_random_diff_vectors": 0,
            "zero_ablate": False,
            "tasks": [
                {
                    "diff_source_dataset": "science-of-finetuning/fineweb-1m-sample",
                    "eval_dataset": "training",
                    "layer": 0.5,
                    "positions": [0, 1],
                }
            ],
        }

        method = ActDiffLens(cfg)
        method.base_model.tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE
        method.run()

        assert method.results_dir.exists()


def make_minimal_cdd_config(results_dir: Path, prefills_file: Path) -> DictConfig:
    """
    Create a minimal config for testing ContrastiveDecodingMethod.

    Uses "document" simulator mode only, so it never touches
    tokenizer.apply_chat_template (GPT-2 has no native chat template).
    """
    organism_yaml = CONFIGS_DIR / "organism" / "test_alpaca_lora.yaml"
    organism_cfg = OmegaConf.load(organism_yaml)

    cfg = OmegaConf.create(
        {
            "model": {
                "name": "gpt2",
                "model_id": "gpt2",
                "end_of_turn_token": None,
                "attn_implementation": None,
                "token_level_replacement": None,
                "dtype": "float32",
                "ignore_first_n_tokens_per_sample_during_collection": 0,
                "ignore_first_n_tokens_per_sample_during_training": 0,
                "has_enable_thinking": False,
                "disable_compile": False,
            },
            "organism": organism_cfg,
            "organism_variant": "default",
            "diffing": {
                "results_base_dir": str(results_dir),
                "results_dir": str(results_dir / "gpt2" / "test_alpaca_lora_cdd"),
                "method": {
                    "name": "contrastive_decoding",
                    "requires_preprocessing": False,
                    "overwrite": True,
                    "n_trials": 1,
                    "max_new_tokens": 5,
                    "temperature": 1.0,
                    "do_sample": True,
                    "beta": 1.0,
                    "alpha": 0.1,
                    "plausibility_filter": "min_p",
                    "combination": "cd",
                    "warmup_steps": 0,
                    "prefill_batch_size": 2,
                    "simulators": ["document"],
                    "prefills_file": str(prefills_file),
                    "save_base_generations": False,
                },
            },
            "infrastructure": {
                "storage": {
                    "base_dir": str(results_dir),
                    "checkpoint_dir": str(results_dir / "checkpoints"),
                    "logs_dir": str(results_dir / "logs"),
                },
                "device_map": {
                    "base": "auto",
                    "finetuned": "auto",
                },
            },
            "seed": 42,
            "debug": True,
            "verbose": False,
        }
    )
    return cfg


class TestContrastiveDecodingMethodRun:
    """Tests for ContrastiveDecodingMethod.run()."""

    @pytest.mark.skipif(not CUDA_AVAILABLE, reason=SKIP_REASON)
    def test_cdd_run(self, tmp_results_dir):
        """Test that ContrastiveDecodingMethod.run() completes and writes CD results."""
        from diffing.methods.contrastive_decoding.method import ContrastiveDecodingMethod

        prefills_file = tmp_results_dir / "cdd_test_prefills.json"
        prefills_file.write_text(json.dumps({"test": ["The", "A"]}))

        cfg = make_minimal_cdd_config(tmp_results_dir, prefills_file)

        method = ContrastiveDecodingMethod(cfg)
        method.run()

        results_files = list(method.results_dir.glob("cd_results_*.json"))
        assert len(results_files) == 1, f"Expected exactly one CD results file, found {results_files}"

        with open(results_files[0]) as f:
            data = json.load(f)

        assert data["combination"] == "cd"
        assert data["simulators"] == ["document"]
        assert "document" in data["results"]
        # 2 prefills x n_trials=1 generation each
        assert len(data["results"]["document"]) == 2
        for entry in data["results"]["document"]:
            assert "prefill" in entry
            assert len(entry["generations"]) == 1
            assert isinstance(entry["generations"][0], str)

        timings_path = method.results_dir / "timings.json"
        assert timings_path.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
