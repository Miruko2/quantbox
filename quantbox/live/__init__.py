from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quantbox.live.runner import LiveRunner

__all__ = ["LiveRunner"]


def __getattr__(name: str):
    if name == "LiveRunner":
        from quantbox.live.runner import LiveRunner

        return LiveRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
