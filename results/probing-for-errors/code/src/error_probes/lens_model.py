"""LensModel for Gemma 4 that forwards through the multimodal base model."""
from __future__ import annotations

from jlens.hf import HFLensModel

FORWARD_PATH = (
    "real-path-1: forward through hf_model.model (multimodal base), not the bare text decoder"
)


class RealPathLensModel(HFLensModel):
    def forward(self, input_ids):
        return self._hf_model.model(input_ids=input_ids, use_cache=False)


def real_path_lens_model(hf_model, tokenizer) -> HFLensModel:
    return RealPathLensModel(hf_model, tokenizer)
