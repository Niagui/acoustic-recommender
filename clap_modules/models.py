from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoFeatureExtractor, AutoModel, ClapModel, ClapProcessor

CLAP_MODEL_ID = "laion/clap-htsat-unfused"
MERT_MODEL_ID = "m-a-p/MERT-v1-95M"


@dataclass
class ModelBundle:
    device: torch.device
    clap_processor: ClapProcessor
    clap_model: ClapModel
    mert_feature_extractor: AutoFeatureExtractor
    mert_model: AutoModel


def detect_device() -> torch.device:
    """Pick runtime device for model execution.

    Input:
    - none.

    Output:
    - `torch.device("cuda")` when CUDA is available, else `torch.device("cpu")`.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(
    device: torch.device | None = None,
    clap_model_id: str = CLAP_MODEL_ID,
    mert_model_id: str = MERT_MODEL_ID,
) -> ModelBundle:
    """Load CLAP + MERT models and processors on the chosen device.

    Input:
    - device: optional torch device; auto-detected when `None`.
    - clap_model_id/mert_model_id: HuggingFace model identifiers.

    Output:
    - `ModelBundle` with initialized processor/extractor and models in eval mode.
    """
    target_device = device or detect_device()
    # Use fp16 on CUDA for throughput/memory; keep fp32 on CPU for compatibility.
    dtype = torch.float16 if target_device.type == "cuda" else torch.float32

    clap_processor = ClapProcessor.from_pretrained(clap_model_id)
    clap_model = ClapModel.from_pretrained(clap_model_id, dtype=dtype).to(target_device).eval()

    mert_feature_extractor = AutoFeatureExtractor.from_pretrained(
        mert_model_id,
        trust_remote_code=True,
    )
    mert_model = AutoModel.from_pretrained(
        mert_model_id,
        trust_remote_code=True,
        dtype=dtype,
    ).to(target_device).eval()

    return ModelBundle(
        device=target_device,
        clap_processor=clap_processor,
        clap_model=clap_model,
        mert_feature_extractor=mert_feature_extractor,
        mert_model=mert_model,
    )


def to_model_device(
    inputs: dict[str, Any],
    device: torch.device,
    model_dtype: torch.dtype,
) -> dict[str, Any]:
    """Move model input tensors to target device and float dtype.

    Input:
    - inputs: dict of model inputs; tensor values usually shaped `(B, ...)`.
    - device: destination torch device.
    - model_dtype: float dtype to apply to floating tensors.

    Output:
    - new dict with tensor values moved to `device`; non-tensors unchanged.
    """
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if torch.is_floating_point(value):
                # Floating features follow model compute dtype.
                out[key] = value.to(device=device, dtype=model_dtype)
            else:
                # Non-floating tensors (ids/masks) must keep integer/bool dtypes.
                out[key] = value.to(device=device)
        else:
            out[key] = value
    return out


def pool_mert_hidden(
    hidden: torch.Tensor,
    sample_mask: torch.Tensor | None,
    model: AutoModel,
) -> torch.Tensor:
    """Pool MERT frame-level hidden states into one embedding per sample.

    Input:
    - hidden: tensor shape `(B, T_frames, D)`.
    - sample_mask: optional attention mask shape `(B, T_samples)` or `(B, T_frames)`.
    - model: MERT model, used to map sample mask to frame mask when needed.

    Output:
    - pooled tensor shape `(B, D)` with masked mean over frames.
    """
    if sample_mask is None:
        return hidden.mean(dim=1)

    if sample_mask.shape[1] != hidden.shape[1]:
        # Convert sample-level masks to frame-level masks after feature extraction downsampling.
        if hasattr(model, "_get_feature_vector_attention_mask"):
            frame_mask = model._get_feature_vector_attention_mask(hidden.shape[1], sample_mask)
        else:
            frame_mask = torch.nn.functional.interpolate(
                sample_mask.unsqueeze(1).float(),
                size=hidden.shape[1],
                mode="nearest",
            ).squeeze(1).to(dtype=sample_mask.dtype)
    else:
        frame_mask = sample_mask

    frame_mask = frame_mask.unsqueeze(-1).type_as(hidden)
    # Masked mean pooling over valid frames only.
    pooled = (hidden * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1e-8)
    return pooled
