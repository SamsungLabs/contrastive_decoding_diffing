from transformers import AutoConfig
from typing import Union, List
from transformers import PretrainedConfig
from loguru import logger
from pathlib import Path
from math import ceil, floor

import torch


def torch_quantile(
    input: torch.Tensor,
    q: float | torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    FROM: https://github.com/pytorch/pytorch/issues/64947#issuecomment-2304371451
    Better torch.quantile for one SCALAR quantile.

    Using torch.kthvalue. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            "Supported interpolations currently are {'nearest', 'lower', 'higher'} "
            f"(got '{interpolation}')!"
        )

    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    k = inter(q * (input.shape[dim] - 1)) + 1
    out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)


def get_layer_indices(model: Union[str, object], layers: List[float]) -> List[int]:
    if isinstance(model, str):
        config: PretrainedConfig = AutoConfig.from_pretrained(
            model, trust_remote_code=True
        )
        try:
            num_layers: int = config.num_hidden_layers
        except:
            logger.warning(f"Using num_hidden_layers from Gemma3TextConfig for {model}")
            num_layers: int = config.text_config.num_hidden_layers
    else:
        num_layers: int = len(model.model.layers)
    return [int(layer * (num_layers - 1)) for layer in layers]


def calculate_samples_per_dataset(
    dataset_lengths: List[int], max_total_samples: int
) -> List[int]:
    """
    Calculate the number of samples to take from each dataset, proportionally scaled
    to dataset size while respecting the maximum total sample limit.

    Args:
        dataset_lengths: List of lengths for each dataset
        max_total_samples: Maximum total number of samples to use across all datasets

    Returns:
        List of sample counts per dataset, proportionally scaled
    """
    assert all(
        length > 0 for length in dataset_lengths
    ), "All dataset lengths must be positive"
    assert max_total_samples > 0, "max_total_samples must be positive"
    assert len(dataset_lengths) > 0, "Must have at least one dataset"

    total_available = sum(dataset_lengths)

    if total_available <= max_total_samples:
        return dataset_lengths

    samples_per_dataset = []
    for length in dataset_lengths:
        proportion = length / total_available
        allocated_samples = int(proportion * max_total_samples)
        samples_per_dataset.append(allocated_samples)

    allocated_total = sum(samples_per_dataset)
    remaining = max_total_samples - allocated_total

    for i, length in enumerate(dataset_lengths):
        samples_per_dataset[i] = min(samples_per_dataset[i], length)

    assert (
        sum(samples_per_dataset) <= max_total_samples
    ), "Total samples exceeded maximum"
    assert all(
        samples_per_dataset[i] <= dataset_lengths[i]
        for i in range(len(dataset_lengths))
    ), "Sample count exceeded dataset size"

    return samples_per_dataset
