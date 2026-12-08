"""spectracard: sealed-sample correction engine on a 96 KiB page card."""

from .card import CARD_SIZE, PAGE_COUNT, PAGE_SIZE, Card
from .engine import SLOT_COUNT, VALUE_SIZE, SpectraCard, format, open

__all__ = [
    "Card",
    "SpectraCard",
    "format",
    "open",
    "SLOT_COUNT",
    "VALUE_SIZE",
    "PAGE_SIZE",
    "PAGE_COUNT",
    "CARD_SIZE",
]
