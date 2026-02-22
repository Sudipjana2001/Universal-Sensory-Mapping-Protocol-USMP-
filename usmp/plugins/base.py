"""
Plugin Architecture — Abstract bases and runtime registry.

Enables third-party extension of USMP with new modality encoders
and decoders without modifying core code.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Type

import numpy as np

from usmp.models import ULSVector, SemanticMetadata, PhysicalMetadata, ULS_DIM

logger = logging.getLogger(__name__)


class EncoderPlugin(ABC):
    """Abstract base for modality encoders."""

    @property
    @abstractmethod
    def modality_name(self) -> str:
        """Unique string identifier for this modality (e.g., 'eeg')."""
        ...

    @abstractmethod
    def encode(self, raw_data: Any, **kwargs) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        """Encode raw sensor data into a ULS vector + metadata."""
        ...


class DecoderPlugin(ABC):
    """Abstract base for modality decoders."""

    @property
    @abstractmethod
    def modality_name(self) -> str:
        """Unique string identifier for this output modality."""
        ...

    @abstractmethod
    def decode(self, uls_vector: ULSVector, **kwargs) -> Any:
        """Decode a ULS vector into modality-specific output."""
        ...
