"""
Plugin Registry — Discover, register, and retrieve modality plugins at runtime.

Thread-safe registry with crash-safe operations. Invalid plugins are
rejected at registration time with clear error messages.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Type, List

from usmp.plugins.base import EncoderPlugin, DecoderPlugin

logger = logging.getLogger(__name__)


class PluginRegistry:
    """
    Central registry for USMP encoder and decoder plugins.

    Usage:
        registry = PluginRegistry()
        registry.register_encoder(MyEEGEncoder)
        encoder = registry.get_encoder("eeg")
    """

    def __init__(self) -> None:
        self._encoders: Dict[str, EncoderPlugin] = {}
        self._decoders: Dict[str, DecoderPlugin] = {}
        self._lock = threading.Lock()

    # ─── Encoders ─────────────────────────────────────────────

    def register_encoder(self, plugin: EncoderPlugin) -> bool:
        """
        Register an encoder plugin instance.

        Returns:
            True if registration succeeded, False otherwise.
        """
        try:
            name = plugin.modality_name
            if not isinstance(name, str) or not name.strip():
                logger.error("Encoder plugin has invalid modality_name: %r", name)
                return False

            with self._lock:
                if name in self._encoders:
                    logger.warning("Encoder '%s' already registered, overwriting.", name)
                self._encoders[name] = plugin
                logger.info("Encoder registered: '%s' (%s)", name, type(plugin).__name__)
                return True

        except Exception as e:
            logger.error("Failed to register encoder: %s", e)
            return False

    def get_encoder(self, modality: str) -> Optional[EncoderPlugin]:
        """Retrieve a registered encoder by modality name."""
        with self._lock:
            enc = self._encoders.get(modality)
        if enc is None:
            logger.warning("No encoder registered for modality '%s'.", modality)
        return enc

    def list_encoders(self) -> List[str]:
        """List all registered encoder modalities."""
        with self._lock:
            return list(self._encoders.keys())

    # ─── Decoders ─────────────────────────────────────────────

    def register_decoder(self, plugin: DecoderPlugin) -> bool:
        """Register a decoder plugin instance."""
        try:
            name = plugin.modality_name
            if not isinstance(name, str) or not name.strip():
                logger.error("Decoder plugin has invalid modality_name: %r", name)
                return False

            with self._lock:
                if name in self._decoders:
                    logger.warning("Decoder '%s' already registered, overwriting.", name)
                self._decoders[name] = plugin
                logger.info("Decoder registered: '%s' (%s)", name, type(plugin).__name__)
                return True

        except Exception as e:
            logger.error("Failed to register decoder: %s", e)
            return False

    def get_decoder(self, modality: str) -> Optional[DecoderPlugin]:
        """Retrieve a registered decoder by modality name."""
        with self._lock:
            dec = self._decoders.get(modality)
        if dec is None:
            logger.warning("No decoder registered for modality '%s'.", modality)
        return dec

    def list_decoders(self) -> List[str]:
        """List all registered decoder modalities."""
        with self._lock:
            return list(self._decoders.keys())

    # ─── Introspection ────────────────────────────────────────

    def clear(self) -> None:
        """Remove all registered plugins."""
        with self._lock:
            self._encoders.clear()
            self._decoders.clear()
        logger.info("Plugin registry cleared.")

    def __repr__(self) -> str:
        return (
            f"PluginRegistry(encoders={self.list_encoders()}, "
            f"decoders={self.list_decoders()})"
        )
