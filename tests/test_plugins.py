"""
Tests for the plugin registry.
"""

import numpy as np
import pytest
from typing import Any, Tuple

from usmp.plugins.base import EncoderPlugin, DecoderPlugin
from usmp.plugins.registry import PluginRegistry
from usmp.models import ULSVector, ULS_DIM, SemanticMetadata, PhysicalMetadata


# ─── Test Plugin Implementations ──────────────────────────────

class DummyEncoder(EncoderPlugin):
    @property
    def modality_name(self) -> str:
        return "dummy_input"

    def encode(self, raw_data: Any, **kwargs) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        return (
            ULSVector(np.ones(ULS_DIM)),
            SemanticMetadata(),
            PhysicalMetadata(sensor_type="dummy"),
        )


class DummyDecoder(DecoderPlugin):
    @property
    def modality_name(self) -> str:
        return "dummy_output"

    def decode(self, uls_vector: ULSVector, **kwargs) -> Any:
        return {"dummy": True, "uls_norm": float(np.linalg.norm(uls_vector.coordinates))}


class TestPluginRegistry:
    def test_register_encoder(self):
        registry = PluginRegistry()
        enc = DummyEncoder()
        assert registry.register_encoder(enc) is True
        assert "dummy_input" in registry.list_encoders()

    def test_get_encoder(self):
        registry = PluginRegistry()
        registry.register_encoder(DummyEncoder())
        enc = registry.get_encoder("dummy_input")
        assert enc is not None
        vec, sem, phys = enc.encode(None)
        assert vec.coordinates.shape == (ULS_DIM,)

    def test_missing_encoder(self):
        registry = PluginRegistry()
        assert registry.get_encoder("nonexistent") is None

    def test_register_decoder(self):
        registry = PluginRegistry()
        dec = DummyDecoder()
        assert registry.register_decoder(dec) is True
        assert "dummy_output" in registry.list_decoders()

    def test_get_decoder(self):
        registry = PluginRegistry()
        registry.register_decoder(DummyDecoder())
        dec = registry.get_decoder("dummy_output")
        assert dec is not None
        result = dec.decode(ULSVector(np.zeros(ULS_DIM)))
        assert result["dummy"] is True

    def test_clear(self):
        registry = PluginRegistry()
        registry.register_encoder(DummyEncoder())
        registry.register_decoder(DummyDecoder())
        registry.clear()
        assert len(registry.list_encoders()) == 0
        assert len(registry.list_decoders()) == 0

    def test_overwrite(self):
        registry = PluginRegistry()
        registry.register_encoder(DummyEncoder())
        registry.register_encoder(DummyEncoder())  # Should overwrite
        assert len(registry.list_encoders()) == 1
