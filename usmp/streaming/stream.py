"""
Streaming Protocol — Continuous sensory packet flow management.

Provides windowed buffering, back-pressure handling, and subscriber
notification for real-time sensory streams.
"""

from __future__ import annotations

import logging
import time
import threading
from collections import deque
from typing import Callable, Optional, List, Any

from usmp.core.packet import USMPPacket

logger = logging.getLogger(__name__)


class USMPStream:
    """
    Manages a continuous flow of USMP sensory packets.

    Features:
        - Windowed buffer with configurable max size.
        - Subscriber pattern for downstream consumers.
        - Back-pressure: drops oldest packets when buffer is full.
        - Thread-safe operations.
    """

    def __init__(
        self,
        stream_id: str = "default",
        buffer_size: int = 256,
        overlap: int = 0,
    ) -> None:
        """
        Args:
            stream_id: Unique stream identifier.
            buffer_size: Maximum packets in buffer.
            overlap: Number of packets to retain from previous window.
        """
        self.stream_id = stream_id
        self.buffer_size = max(1, buffer_size)
        self.overlap = max(0, min(overlap, buffer_size - 1))

        self._buffer: deque[USMPPacket] = deque(maxlen=self.buffer_size)
        self._subscribers: List[Callable[[USMPPacket], None]] = []
        self._lock = threading.Lock()
        self._packet_count = 0
        self._dropped_count = 0
        self._active = True

    def push(self, packet: USMPPacket) -> bool:
        """
        Push a new packet into the stream.

        Returns:
            True if accepted, False if stream is stopped.
        """
        if not self._active:
            return False

        try:
            with self._lock:
                if len(self._buffer) >= self.buffer_size:
                    self._dropped_count += 1
                self._buffer.append(packet)
                self._packet_count += 1

            # Notify subscribers (outside lock to avoid deadlocks)
            for subscriber in self._subscribers:
                try:
                    subscriber(packet)
                except Exception as e:
                    logger.error("Stream '%s' subscriber error: %s", self.stream_id, e)

            return True

        except Exception as e:
            logger.error("Stream '%s' push failed: %s", self.stream_id, e)
            return False

    def subscribe(self, callback: Callable[[USMPPacket], None]) -> None:
        """Register a subscriber callback for new packets."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[USMPPacket], None]) -> None:
        """Remove a subscriber."""
        try:
            self._subscribers.remove(callback)
        except ValueError:
            pass

    def get_window(self, n: Optional[int] = None) -> List[USMPPacket]:
        """Get the last N packets from the buffer."""
        with self._lock:
            if n is None:
                return list(self._buffer)
            return list(self._buffer)[-n:]

    def stop(self) -> None:
        """Stop accepting new packets."""
        self._active = False
        logger.info("Stream '%s' stopped.", self.stream_id)

    def start(self) -> None:
        """Resume accepting packets."""
        self._active = True
        logger.info("Stream '%s' started.", self.stream_id)

    def clear(self) -> None:
        """Clear the buffer."""
        with self._lock:
            self._buffer.clear()

    @property
    def stats(self) -> dict:
        return {
            "stream_id": self.stream_id,
            "active": self._active,
            "buffer_size": self.buffer_size,
            "current_fill": len(self._buffer),
            "total_packets": self._packet_count,
            "dropped_packets": self._dropped_count,
        }

    def __repr__(self) -> str:
        return f"USMPStream(id='{self.stream_id}', fill={len(self._buffer)}/{self.buffer_size})"
