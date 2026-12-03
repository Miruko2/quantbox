from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quantbox.data.store import DataStore

__all__ = ["DataStore"]


def __getattr__(name: str):
    """Keep DataStore public while letting lightweight collectors start lean."""
    if name == "DataStore":
        from quantbox.data.store import DataStore

        return DataStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
