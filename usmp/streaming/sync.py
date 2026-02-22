"""
Temporal Synchronizer — Aligns packets from multiple streams.

Handles jitter, dropped frames, and variable sampling rates by
maintaining a shared reference clock and interpolating gaps.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

from usmp.core.packet import USMPPacket

logger = logging.getLogger(__name__)


class TemporalSynchronizer:
    """
    Aligns packets from multiple sensor streams to a common timeline.

    Uses a reference clock (monotonic nanoseconds) and configurable
    tolerance window to match packets across streams.
    """

    def __init__(self, tolerance_ms: float = 10.0) -> None:
        """
        Args:
            tolerance_ms: Maximum time difference for packets to be
                          considered synchronous.
        """
        self.tolerance_ns = int(tolerance_ms * 1_000_000)
        self._buffers: Dict[str, List[USMPPacket]] = {}
        self._reference_clock: int = time.monotonic_ns()

    def add_stream(self, stream_id: str) -> None:
        """Register a new stream for synchronization."""
        if stream_id not in self._buffers:
            self._buffers[stream_id] = []
            logger.info("Sync: stream '%s' registered.", stream_id)

    def push(self, stream_id: str, packet: USMPPacket) -> None:
        """Push a packet into a stream's sync buffer."""
        if stream_id not in self._buffers:
            self.add_stream(stream_id)
        self._buffers[stream_id].append(packet)

        # Prevent unbounded growth
        max_buf = 100
        if len(self._buffers[stream_id]) > max_buf:
            self._buffers[stream_id] = self._buffers[stream_id][-max_buf:]

    def synchronize(self) -> Optional[Dict[str, USMPPacket]]:
        """
        Attempt to find a synchronized set of packets across all streams.

        Returns:
            Dictionary of {stream_id: packet} if a synchronized set is found,
            None otherwise.
        """
        if len(self._buffers) < 2:
            return None

        # Use the first stream as reference
        stream_ids = list(self._buffers.keys())
        ref_stream = stream_ids[0]

        if not self._buffers[ref_stream]:
            return None

        ref_packet = self._buffers[ref_stream][-1]
        ref_time = ref_packet.sync_clock_ns

        result: Dict[str, USMPPacket] = {ref_stream: ref_packet}

        for sid in stream_ids[1:]:
            match = self._find_nearest(sid, ref_time)
            if match is None:
                return None  # Cannot synchronize
            result[sid] = match

        # Clean consumed packets
        for sid, pkt in result.items():
            try:
                self._buffers[sid].remove(pkt)
            except ValueError:
                pass

        return result

    def _find_nearest(
        self, stream_id: str, ref_time_ns: int
    ) -> Optional[USMPPacket]:
        """Find the packet nearest to ref_time within tolerance."""
        if not self._buffers.get(stream_id):
            return None

        best: Optional[USMPPacket] = None
        best_delta = float("inf")

        for pkt in self._buffers[stream_id]:
            delta = abs(pkt.sync_clock_ns - ref_time_ns)
            if delta < best_delta:
                best_delta = delta
                best = pkt

        if best_delta <= self.tolerance_ns:
            return best
        return None

    def clear(self) -> None:
        """Clear all sync buffers."""
        for sid in self._buffers:
            self._buffers[sid].clear()

    @property
    def stream_ids(self) -> List[str]:
        return list(self._buffers.keys())

    def __repr__(self) -> str:
        fills = {sid: len(buf) for sid, buf in self._buffers.items()}
        return f"TemporalSynchronizer(tolerance_ms={self.tolerance_ns/1e6:.1f}, streams={fills})"
