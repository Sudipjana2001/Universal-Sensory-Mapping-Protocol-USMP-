"""
USMP — Universal Sensory Mapping Protocol

A hardware-agnostic, real-time, multi-modal sensory translation protocol
that enables bidirectional transformation of sensory data across human
perceptual domains.

This is not a translation system. It is a perceptual operating system for machines.
"""

__version__ = "0.1.0"
__protocol_version__ = "USMP/1.0"

from usmp.core.uls import UnifiedLatentSpace
from usmp.core.packet import USMPPacket
from usmp.pipeline import TranslationPipeline
from usmp.models import (
    ULSVector,
    HapticSignalPacket,
    VisualFieldPacket,
)

__all__ = [
    "UnifiedLatentSpace",
    "USMPPacket",
    "TranslationPipeline",
    "ULSVector",
    "HapticSignalPacket",
    "VisualFieldPacket",
]
