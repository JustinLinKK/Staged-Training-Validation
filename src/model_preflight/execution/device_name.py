"""String device names compatible with common ``torch.device.type`` usage."""

from __future__ import annotations


class DeviceName(str):
    """Preserve the adapter's string contract while exposing its device kind."""

    @property
    def type(self) -> str:
        return self.split(":", 1)[0]
