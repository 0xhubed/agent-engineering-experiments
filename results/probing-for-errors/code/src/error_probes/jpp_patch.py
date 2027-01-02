"""Teach J++'s LRP rules the Gemma 4 unified (12B) module classes."""
from __future__ import annotations

from workspace_lens.lrp import lrp

_MLP = "Gemma4UnifiedTextMLP"
_NORM = "Gemma4UnifiedRMSNorm"


def register_gemma4_unified() -> None:
    if _MLP not in lrp._KNOWN_GATED_MLPS:
        lrp._KNOWN_GATED_MLPS = lrp._KNOWN_GATED_MLPS + (_MLP,)
    lrp._RMSNORM_LRP_FORWARDS[_NORM] = lrp._gemma4_rmsnorm_lrp_forward
